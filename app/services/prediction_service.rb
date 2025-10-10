# frozen_string_literal: true

class PredictionService
  def initialize(training_model)
    @training_model = training_model
    @tokenizer = nil
    @model = nil
  end

  def predict(input_text, decoder_type:, **options)
    # Load tokenizer and model
    load_resources

    # Set MECAB_PATH
    ENV['MECAB_PATH'] ||= '/opt/homebrew/lib/libmecab.dylib'
    require 'natto' unless defined?(Natto)

    # Tokenize input
    input_tokens = @tokenizer.tokenize(input_text)

    # Get predictions from N-gram model
    max_tokens = options[:max_tokens] || 10
    temperature = options[:temperature] || 1.0
    top_k = options[:top_k] || 10

    generated_tokens = []
    current_context = input_tokens.dup

    max_tokens.times do
      # Get next token prediction
      prediction_result = @model.predict(current_context, top_k: top_k)

      break if prediction_result[:predictions].empty?

      # Select next token based on decoder type
      next_token, probability = select_next_token(
        prediction_result[:predictions],
        decoder_type: decoder_type,
        temperature: temperature,
        top_k: options[:top_k],
        top_p: options[:top_p]
      )

      break if next_token.nil? || next_token == '<END>'

      # Add to generated tokens
      generated_tokens << {
        token: next_token,
        probability: probability,
        candidates: prediction_result[:predictions].first(5) # Top 5 candidates
      }

      # Update context
      current_context << next_token
    end

    # Prepare response
    {
      input_text: input_text,
      generated_text: generated_tokens.map { |t| t[:token] }.join(''),
      input_tokens: extract_input_tokens(input_text),
      candidate_tokens: extract_candidate_tokens(generated_tokens),
      tokens_generated: generated_tokens.size
    }
  end

  private

  def load_resources
    return if @tokenizer && @model

    # Load tokenizer
    require_relative '../../lib/tokenizer'
    @tokenizer = Tokenizer.new

    unless File.exist?(@training_model.vocab_path)
      raise "Vocabulary file not found: #{@training_model.vocab_path}"
    end

    @tokenizer.load_vocab(@training_model.vocab_path)

    # Load N-gram model
    require_relative '../../lib/ml/ngram_model'

    model_path = @training_model.model_path

    unless File.exist?(model_path)
      raise "Model file not found: #{model_path}"
    end

    @model = ML::NgramModel.load(model_path)

    Rails.logger.info "Loaded N-gram model: #{@model.stats.inspect}"
  end

  def select_next_token(predictions, decoder_type:, temperature:, top_k: nil, top_p: nil)
    return [nil, 0.0] if predictions.empty?

    case decoder_type
    when 'greedy'
      # Always select the most probable token
      pred = predictions.first
      [pred[:token], pred[:probability]]

    when 'temperature'
      # Sample with temperature
      sample_with_temperature(predictions, temperature)

    when 'topk'
      # Sample from top K tokens
      k = top_k || 50
      top_predictions = predictions.first(k)
      sample_with_temperature(top_predictions, temperature)

    when 'topp'
      # Nucleus sampling (Top-P)
      p_threshold = top_p || 0.9
      nucleus_predictions = nucleus_sample(predictions, p_threshold)
      sample_with_temperature(nucleus_predictions, temperature)

    when 'beam'
      # For N-gram, beam search is similar to greedy for single step
      pred = predictions.first
      [pred[:token], pred[:probability]]

    else
      # Default to greedy
      pred = predictions.first
      [pred[:token], pred[:probability]]
    end
  end

  def sample_with_temperature(predictions, temperature)
    return [nil, 0.0] if predictions.empty?

    if temperature <= 0.01
      # Greedy
      pred = predictions.first
      return [pred[:token], pred[:probability]]
    end

    # Apply temperature
    probs = predictions.map { |p| p[:probability] ** (1.0 / temperature) }
    sum = probs.sum

    # Normalize
    probs = probs.map { |p| p / sum }

    # Sample
    r = rand
    cumsum = 0.0
    predictions.each_with_index do |pred, i|
      cumsum += probs[i]
      return [pred[:token], pred[:probability]] if r <= cumsum
    end

    # Fallback
    pred = predictions.first
    [pred[:token], pred[:probability]]
  end

  def nucleus_sample(predictions, p_threshold)
    cumsum = 0.0
    nucleus = []

    predictions.each do |pred|
      cumsum += pred[:probability]
      nucleus << pred
      break if cumsum >= p_threshold
    end

    nucleus.empty? ? [predictions.first] : nucleus
  end

  def extract_input_tokens(input_text)
    tokens = @tokenizer.tokenize(input_text)
    tokens.map.with_index do |token, idx|
      {
        position: idx,
        token: token,
        id: @tokenizer.token_to_id(token)
      }
    end
  end

  def extract_candidate_tokens(generated_tokens)
    return [] if generated_tokens.empty?

    # Get candidates from the last generated token
    last_token = generated_tokens.last
    candidates = last_token[:candidates] || []

    candidates.map do |candidate|
      {
        token: candidate[:token],
        id: @tokenizer.token_to_id(candidate[:token]) || 0,
        probability: candidate[:probability]
      }
    end
  end
end
