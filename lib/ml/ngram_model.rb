# frozen_string_literal: true

module ML
  # N-gram Language Model
  # A simple probabilistic model for predicting next words based on context
  class NgramModel
    attr_reader :n, :ngrams, :vocab, :total_tokens

    # @param n [Integer] N-gram order (2 for bigram, 3 for trigram, etc.)
    def initialize(n: 3)
      @n = n
      @ngrams = Hash.new { |h, k| h[k] = Hash.new(0) }
      @vocab = Set.new
      @total_tokens = 0
    end

    # Train the model on tokenized texts
    # @param texts [Array<Array<String>>] Array of tokenized texts
    def train(texts)
      texts.each do |tokens|
        # Add special tokens
        padded_tokens = ['<START>'] * (@n - 1) + tokens + ['<END>']
        @vocab.merge(padded_tokens)

        # Count n-grams
        padded_tokens.each_cons(@n) do |ngram|
          context = ngram[0...-1].join(' ')
          next_word = ngram.last
          @ngrams[context][next_word] += 1
          @total_tokens += 1
        end
      end

      Rails.logger.info "Trained N-gram model (n=#{@n}): #{@ngrams.size} contexts, #{@vocab.size} unique words"
    end

    # Predict next word given context
    # @param context [Array<String>] Context tokens
    # @param top_k [Integer] Number of top predictions to return
    # @return [Hash] Prediction results
    def predict(context, top_k: 10)
      # Pad context if needed
      padded_context = ['<START>'] * [@n - 1 - context.length, 0].max + context

      # Get last (n-1) tokens as context
      context_tokens = padded_context.last(@n - 1)

      # Try progressively shorter contexts (backoff)
      context_length = context_tokens.length
      while context_length >= 1
        context_key = context_tokens.last(context_length).join(' ')
        candidates = @ngrams[context_key]

        unless candidates.empty?
          # Calculate probabilities
          total_count = candidates.values.sum.to_f
          predictions = candidates.map do |word, count|
            {
              token: word,
              count: count,
              probability: count / total_count
            }
          end

          # Sort by probability and take top k
          predictions = predictions.sort_by { |p| -p[:probability] }.take(top_k)

          return {
            context: padded_context,
            predictions: predictions,
            total_candidates: candidates.size,
            context_count: total_count.to_i
          }
        end

        # Backoff: try shorter context
        context_length -= 1
      end

      # No prediction possible
      {
        context: padded_context,
        predictions: [],
        total_candidates: 0
      }
    end

    # Generate text by sampling from the model
    # @param seed [Array<String>] Starting tokens
    # @param max_length [Integer] Maximum number of tokens to generate
    # @param temperature [Float] Sampling temperature (higher = more random)
    # @return [String] Generated text
    def generate(seed: [], max_length: 50, temperature: 1.0)
      context = seed.empty? ? ['<START>'] * (@n - 1) : seed.dup
      generated = []

      max_length.times do
        result = predict(context, top_k: 50)
        break if result[:predictions].empty?

        # Sample from predictions using temperature
        next_word = sample_word(result[:predictions], temperature: temperature)
        break if next_word == '<END>'

        generated << next_word
        context << next_word
        context = context.last(@n - 1) # Keep only last (n-1) tokens
      end

      generated.join('')
    end

    # Save model to file
    # @param filepath [String] Path to save file
    def save(filepath)
      # Convert nested hashes with default procs to regular hashes
      # Both outer and inner hashes need conversion since both have default procs
      ngrams_serializable = @ngrams.each_with_object({}) do |(context, words), h|
        # Convert inner hash (word counts) to plain hash without default proc
        h[context] = words.each_with_object({}) { |(word, count), inner_h| inner_h[word] = count }
      end

      data = {
        n: @n,
        ngrams: ngrams_serializable,
        vocab: @vocab.to_a,
        total_tokens: @total_tokens
      }

      File.open(filepath, 'wb') do |f|
        f.write(Marshal.dump(data))
      end

      Rails.logger.info "Saved N-gram model to #{filepath}"
    end

    # Load model from file
    # @param filepath [String] Path to model file
    # @return [NgramModel] Loaded model
    def self.load(filepath)
      data = Marshal.load(File.binread(filepath))

      model = new(n: data[:n])
      model.instance_variable_set(:@ngrams, data[:ngrams].each_with_object(Hash.new { |h, k| h[k] = Hash.new(0) }) { |(k, v), h| h[k] = v })
      model.instance_variable_set(:@vocab, Set.new(data[:vocab]))
      model.instance_variable_set(:@total_tokens, data[:total_tokens])

      model
    end

    # Get model statistics
    # @return [Hash] Model statistics
    def stats
      {
        n: @n,
        vocab_size: @vocab.size,
        total_contexts: @ngrams.size,
        total_tokens: @total_tokens,
        avg_candidates_per_context: @ngrams.values.map(&:size).sum.to_f / [@ngrams.size, 1].max
      }
    end

    private

    # Backoff to shorter context when current context not found
    def backoff_predict(context, top_k: 10)
      # If context is too short, return empty result to avoid infinite loop
      if context.length <= 1
        return {
          context: context,
          predictions: [],
          total_candidates: 0
        }
      end

      # Try with shorter context (remove first token)
      shorter_context = context[1..]
      predict(shorter_context, top_k: top_k)
    end

    # Sample a word from predictions using temperature
    def sample_word(predictions, temperature: 1.0)
      # Apply temperature to probabilities
      if temperature == 0.0
        # Greedy: always pick the most probable
        return predictions.first[:token]
      end

      probs = predictions.map { |p| p[:probability] ** (1.0 / temperature) }
      sum = probs.sum

      # Normalize
      probs = probs.map { |p| p / sum }

      # Sample
      r = rand
      cumsum = 0.0
      predictions.each_with_index do |pred, i|
        cumsum += probs[i]
        return pred[:token] if r <= cumsum
      end

      # Fallback
      predictions.first[:token]
    end
  end
end
