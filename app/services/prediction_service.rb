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

    # Create decoder based on type
    decoder = create_decoder(decoder_type, options)

    # Generate prediction
    result = decoder.generate(input_text, max_new_tokens: options[:max_tokens] || 10, **decoder_options(decoder_type, options))

    # Prepare response
    {
      input_text: input_text,
      generated_text: result[:generated_text],
      input_tokens: extract_input_tokens(input_text),
      candidate_tokens: extract_candidate_tokens(result),
      tokens_generated: result[:total_tokens]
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

    # Load model configuration
    require_relative '../../lib/ml/transformer'
    require_relative '../../lib/ml/inference'

    @model = ML::Transformer.new(
      vocab_size: @training_model.vocab_size,
      d_model: @training_model.d_model,
      num_heads: @training_model.num_heads,
      num_encoder_layers: @training_model.num_encoder_layers,
      num_decoder_layers: @training_model.num_decoder_layers,
      d_ff: @training_model.d_ff,
      max_len: @training_model.max_len,
      dropout_rate: @training_model.dropout_rate
    )

    # In production, you would load trained weights here
    # For now, the model has random weights
  end

  def create_decoder(decoder_type, options)
    case decoder_type
    when 'greedy'
      ML::Inference::GreedyDecoder.new(
        model: @model,
        tokenizer: @tokenizer,
        max_length: options[:max_tokens] || 50
      )
    when 'temperature'
      ML::Inference::TemperatureDecoder.new(
        model: @model,
        tokenizer: @tokenizer,
        temperature: options[:temperature] || 1.0,
        max_length: options[:max_tokens] || 50
      )
    when 'topk'
      ML::Inference::TopKDecoder.new(
        model: @model,
        tokenizer: @tokenizer,
        k: options[:top_k] || 50,
        temperature: options[:temperature] || 1.0,
        max_length: options[:max_tokens] || 50
      )
    when 'topp'
      ML::Inference::TopPDecoder.new(
        model: @model,
        tokenizer: @tokenizer,
        p: options[:top_p] || 0.9,
        temperature: options[:temperature] || 1.0,
        max_length: options[:max_tokens] || 50
      )
    when 'beam'
      ML::Inference::BeamSearchDecoder.new(
        model: @model,
        tokenizer: @tokenizer,
        beam_width: options[:beam_width] || 5,
        max_length: options[:max_tokens] || 50
      )
    else
      raise "Unknown decoder type: #{decoder_type}"
    end
  end

  def decoder_options(decoder_type, options)
    case decoder_type
    when 'temperature'
      { temperature: options[:temperature], return_top_k: 5 }
    when 'topk'
      { k: options[:top_k], temperature: options[:temperature] }
    when 'topp'
      { p: options[:top_p], temperature: options[:temperature] }
    when 'beam'
      { beam_width: options[:beam_width], return_n_best: 3 }
    else
      {}
    end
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

  def extract_candidate_tokens(result)
    return [] unless result[:tokens]

    # Get the last generated token with candidates
    last_token_with_candidates = result[:tokens].reverse.find { |t| t[:candidates] }

    if last_token_with_candidates && last_token_with_candidates[:candidates]
      last_token_with_candidates[:candidates].map do |candidate|
        {
          token: candidate[:token],
          id: candidate[:id],
          probability: candidate[:probability]
        }
      end
    else
      # If no candidates, just return the generated tokens
      result[:tokens].map do |token_info|
        {
          token: token_info[:token],
          id: token_info[:id],
          probability: token_info[:probability] || token_info[:nucleus_probability] || 0.0
        }
      end
    end
  end
end
