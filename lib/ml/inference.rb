# frozen_string_literal: true

require 'numo/narray'

module ML
  # Text generation and inference utilities
  module Inference
    # Greedy decoder - always selects the most likely token
    class GreedyDecoder
      # @param model [ML::Transformer] Transformer model
      # @param tokenizer [Tokenizer] Tokenizer instance
      # @param max_length [Integer] Maximum generation length
      def initialize(model:, tokenizer:, max_length: 50)
        @model = model
        @tokenizer = tokenizer
        @max_length = max_length
      end

      # Generate text using greedy decoding
      # @param input_text [String] Input text
      # @param max_new_tokens [Integer] Maximum number of tokens to generate
      # @return [Hash] Generated text and token information
      def generate(input_text, max_new_tokens: nil)
        max_new_tokens ||= @max_length

        # Tokenize input
        input_ids = @tokenizer.text_to_ids(input_text, add_special_tokens: true)
        src_ids = Numo::Int32.cast(input_ids)
        src_ids = src_ids.reshape(1, src_ids.size)

        # Encode source
        encoder_output = @model.encode(src_ids)

        # Initialize target with BOS token
        tgt_ids = [Tokenizer::BOS_ID]
        generated_tokens = []

        max_new_tokens.times do
          # Convert target to tensor
          tgt_tensor = Numo::Int32.cast(tgt_ids)
          tgt_tensor = tgt_tensor.reshape(1, tgt_tensor.size)

          # Create look-ahead mask
          tgt_mask = ML::Decoder.create_look_ahead_mask(tgt_ids.length)

          # Decode
          logits = @model.decode(tgt_tensor, encoder_output, tgt_mask: tgt_mask)

          # Get last token's logits
          last_logits = logits[0, -1, true]

          # Greedy selection (argmax)
          next_token_id = last_logits.max_index

          # Stop if EOS token
          break if next_token_id == Tokenizer::EOS_ID

          # Add to sequence
          tgt_ids << next_token_id
          generated_tokens << {
            token: @tokenizer.id2word[next_token_id],
            id: next_token_id,
            probability: get_probability(last_logits, next_token_id)
          }
        end

        # Decode generated tokens
        generated_text = @tokenizer.ids_to_text(tgt_ids[1..-1]) # Remove BOS

        {
          input_text: input_text,
          generated_text: generated_text,
          tokens: generated_tokens,
          total_tokens: generated_tokens.length
        }
      end

      private

      def get_probability(logits, token_id)
        # Convert logits to probabilities
        probs = softmax(logits)
        probs[token_id]
      end

      def softmax(x)
        exp_x = Numo::NMath.exp(x - x.max)
        exp_x / exp_x.sum
      end
    end

    # Temperature sampling decoder
    class TemperatureDecoder
      # @param model [ML::Transformer] Transformer model
      # @param tokenizer [Tokenizer] Tokenizer instance
      # @param temperature [Float] Temperature for sampling (default: 1.0)
      # @param max_length [Integer] Maximum generation length
      def initialize(model:, tokenizer:, temperature: 1.0, max_length: 50)
        @model = model
        @tokenizer = tokenizer
        @temperature = temperature
        @max_length = max_length
      end

      # Generate text using temperature sampling
      # @param input_text [String] Input text
      # @param max_new_tokens [Integer] Maximum number of tokens to generate
      # @param temperature [Float, nil] Override temperature for this generation
      # @param return_top_k [Integer, nil] Return top K candidates for each position
      # @return [Hash] Generated text and token information
      def generate(input_text, max_new_tokens: nil, temperature: nil, return_top_k: nil)
        max_new_tokens ||= @max_length
        temperature ||= @temperature

        # Tokenize input
        input_ids = @tokenizer.text_to_ids(input_text, add_special_tokens: true)
        src_ids = Numo::Int32.cast(input_ids)
        src_ids = src_ids.reshape(1, src_ids.size)

        # Encode source
        encoder_output = @model.encode(src_ids)

        # Initialize target with BOS token
        tgt_ids = [Tokenizer::BOS_ID]
        generated_tokens = []

        max_new_tokens.times do
          # Convert target to tensor
          tgt_tensor = Numo::Int32.cast(tgt_ids)
          tgt_tensor = tgt_tensor.reshape(1, tgt_tensor.size)

          # Create look-ahead mask
          tgt_mask = ML::Decoder.create_look_ahead_mask(tgt_ids.length)

          # Decode
          logits = @model.decode(tgt_tensor, encoder_output, tgt_mask: tgt_mask)

          # Get last token's logits
          last_logits = logits[0, -1, true]

          # Apply temperature
          scaled_logits = last_logits / temperature

          # Convert to probabilities
          probs = softmax(scaled_logits)

          # Sample from distribution
          next_token_id = sample_from_distribution(probs)

          # Stop if EOS token
          break if next_token_id == Tokenizer::EOS_ID

          # Prepare token info
          token_info = {
            token: @tokenizer.id2word[next_token_id],
            id: next_token_id,
            probability: probs[next_token_id]
          }

          # Add top-k candidates if requested
          if return_top_k
            token_info[:candidates] = get_top_k_candidates(probs, return_top_k)
          end

          # Add to sequence
          tgt_ids << next_token_id
          generated_tokens << token_info
        end

        # Decode generated tokens
        generated_text = @tokenizer.ids_to_text(tgt_ids[1..-1]) # Remove BOS

        {
          input_text: input_text,
          generated_text: generated_text,
          tokens: generated_tokens,
          total_tokens: generated_tokens.length,
          temperature: temperature
        }
      end

      private

      def softmax(x)
        exp_x = Numo::NMath.exp(x - x.max)
        exp_x / exp_x.sum
      end

      def sample_from_distribution(probs)
        # Convert to cumulative distribution
        cumsum = probs.cumsum

        # Sample random value
        r = rand

        # Find first index where cumsum >= r
        probs.size.times do |i|
          return i if cumsum[i] >= r
        end

        # Fallback to last index
        probs.size - 1
      end

      def get_top_k_candidates(probs, k)
        # Get indices sorted by probability (descending)
        indices = probs.to_a.each_with_index.sort_by { |p, _| -p }.map(&:last)

        # Return top k
        indices.take(k).map do |idx|
          {
            token: @tokenizer.id2word[idx],
            id: idx,
            probability: probs[idx]
          }
        end
      end
    end

    # Top-K sampling decoder
    class TopKDecoder
      # @param model [ML::Transformer] Transformer model
      # @param tokenizer [Tokenizer] Tokenizer instance
      # @param k [Integer] Number of top tokens to consider
      # @param temperature [Float] Temperature for sampling
      # @param max_length [Integer] Maximum generation length
      def initialize(model:, tokenizer:, k: 50, temperature: 1.0, max_length: 50)
        @model = model
        @tokenizer = tokenizer
        @k = k
        @temperature = temperature
        @max_length = max_length
      end

      # Generate text using Top-K sampling
      # @param input_text [String] Input text
      # @param max_new_tokens [Integer] Maximum number of tokens to generate
      # @param k [Integer, nil] Override k for this generation
      # @param temperature [Float, nil] Override temperature
      # @return [Hash] Generated text and token information
      def generate(input_text, max_new_tokens: nil, k: nil, temperature: nil)
        max_new_tokens ||= @max_length
        k ||= @k
        temperature ||= @temperature

        # Tokenize input
        input_ids = @tokenizer.text_to_ids(input_text, add_special_tokens: true)
        src_ids = Numo::Int32.cast(input_ids)
        src_ids = src_ids.reshape(1, src_ids.size)

        # Encode source
        encoder_output = @model.encode(src_ids)

        # Initialize target with BOS token
        tgt_ids = [Tokenizer::BOS_ID]
        generated_tokens = []

        max_new_tokens.times do
          # Convert target to tensor
          tgt_tensor = Numo::Int32.cast(tgt_ids)
          tgt_tensor = tgt_tensor.reshape(1, tgt_tensor.size)

          # Create look-ahead mask
          tgt_mask = ML::Decoder.create_look_ahead_mask(tgt_ids.length)

          # Decode
          logits = @model.decode(tgt_tensor, encoder_output, tgt_mask: tgt_mask)

          # Get last token's logits
          last_logits = logits[0, -1, true]

          # Apply temperature
          scaled_logits = last_logits / temperature

          # Convert to probabilities
          probs = softmax(scaled_logits)

          # Top-K filtering
          top_k_probs, top_k_indices = get_top_k(probs, k)

          # Normalize top-k probabilities
          top_k_probs = top_k_probs / top_k_probs.sum

          # Sample from top-k distribution
          sampled_idx = sample_from_distribution(top_k_probs)
          next_token_id = top_k_indices[sampled_idx]

          # Stop if EOS token
          break if next_token_id == Tokenizer::EOS_ID

          # Add to sequence
          tgt_ids << next_token_id
          generated_tokens << {
            token: @tokenizer.id2word[next_token_id],
            id: next_token_id,
            probability: probs[next_token_id],
            top_k_probability: top_k_probs[sampled_idx]
          }
        end

        # Decode generated tokens
        generated_text = @tokenizer.ids_to_text(tgt_ids[1..-1]) # Remove BOS

        {
          input_text: input_text,
          generated_text: generated_text,
          tokens: generated_tokens,
          total_tokens: generated_tokens.length,
          k: k,
          temperature: temperature
        }
      end

      private

      def softmax(x)
        exp_x = Numo::NMath.exp(x - x.max)
        exp_x / exp_x.sum
      end

      def get_top_k(probs, k)
        # Get indices sorted by probability (descending)
        sorted_pairs = probs.to_a.each_with_index.sort_by { |p, _| -p }

        # Take top k
        top_k_pairs = sorted_pairs.take([k, probs.size].min)

        top_k_probs = Numo::DFloat[top_k_pairs.map(&:first)]
        top_k_indices = top_k_pairs.map(&:last)

        [top_k_probs, top_k_indices]
      end

      def sample_from_distribution(probs)
        cumsum = probs.cumsum
        r = rand

        probs.size.times do |i|
          return i if cumsum[i] >= r
        end

        probs.size - 1
      end
    end

    # Top-P (Nucleus) sampling decoder
    class TopPDecoder
      # @param model [ML::Transformer] Transformer model
      # @param tokenizer [Tokenizer] Tokenizer instance
      # @param p [Float] Cumulative probability threshold (0.0 to 1.0)
      # @param temperature [Float] Temperature for sampling
      # @param max_length [Integer] Maximum generation length
      def initialize(model:, tokenizer:, p: 0.9, temperature: 1.0, max_length: 50)
        @model = model
        @tokenizer = tokenizer
        @p = p
        @temperature = temperature
        @max_length = max_length
      end

      # Generate text using Top-P (Nucleus) sampling
      # @param input_text [String] Input text
      # @param max_new_tokens [Integer] Maximum number of tokens to generate
      # @param p [Float, nil] Override p for this generation
      # @param temperature [Float, nil] Override temperature
      # @return [Hash] Generated text and token information
      def generate(input_text, max_new_tokens: nil, p: nil, temperature: nil)
        max_new_tokens ||= @max_length
        p ||= @p
        temperature ||= @temperature

        # Tokenize input
        input_ids = @tokenizer.text_to_ids(input_text, add_special_tokens: true)
        src_ids = Numo::Int32.cast(input_ids)
        src_ids = src_ids.reshape(1, src_ids.size)

        # Encode source
        encoder_output = @model.encode(src_ids)

        # Initialize target with BOS token
        tgt_ids = [Tokenizer::BOS_ID]
        generated_tokens = []

        max_new_tokens.times do
          # Convert target to tensor
          tgt_tensor = Numo::Int32.cast(tgt_ids)
          tgt_tensor = tgt_tensor.reshape(1, tgt_tensor.size)

          # Create look-ahead mask
          tgt_mask = ML::Decoder.create_look_ahead_mask(tgt_ids.length)

          # Decode
          logits = @model.decode(tgt_tensor, encoder_output, tgt_mask: tgt_mask)

          # Get last token's logits
          last_logits = logits[0, -1, true]

          # Apply temperature
          scaled_logits = last_logits / temperature

          # Convert to probabilities
          probs = softmax(scaled_logits)

          # Top-P filtering
          nucleus_probs, nucleus_indices = get_nucleus(probs, p)

          # Normalize nucleus probabilities
          nucleus_probs = nucleus_probs / nucleus_probs.sum

          # Sample from nucleus distribution
          sampled_idx = sample_from_distribution(nucleus_probs)
          next_token_id = nucleus_indices[sampled_idx]

          # Stop if EOS token
          break if next_token_id == Tokenizer::EOS_ID

          # Add to sequence
          tgt_ids << next_token_id
          generated_tokens << {
            token: @tokenizer.id2word[next_token_id],
            id: next_token_id,
            probability: probs[next_token_id],
            nucleus_probability: nucleus_probs[sampled_idx],
            nucleus_size: nucleus_indices.length
          }
        end

        # Decode generated tokens
        generated_text = @tokenizer.ids_to_text(tgt_ids[1..-1]) # Remove BOS

        {
          input_text: input_text,
          generated_text: generated_text,
          tokens: generated_tokens,
          total_tokens: generated_tokens.length,
          p: p,
          temperature: temperature
        }
      end

      private

      def softmax(x)
        exp_x = Numo::NMath.exp(x - x.max)
        exp_x / exp_x.sum
      end

      def get_nucleus(probs, p)
        # Sort probabilities in descending order
        sorted_pairs = probs.to_a.each_with_index.sort_by { |prob, _| -prob }

        # Find nucleus - smallest set with cumulative probability >= p
        cumsum = 0.0
        nucleus_pairs = []

        sorted_pairs.each do |prob, idx|
          nucleus_pairs << [prob, idx]
          cumsum += prob
          break if cumsum >= p
        end

        nucleus_probs = Numo::DFloat[nucleus_pairs.map(&:first)]
        nucleus_indices = nucleus_pairs.map(&:last)

        [nucleus_probs, nucleus_indices]
      end

      def sample_from_distribution(probs)
        cumsum = probs.cumsum
        r = rand

        probs.size.times do |i|
          return i if cumsum[i] >= r
        end

        probs.size - 1
      end
    end

    # Beam search decoder for more coherent generation
    class BeamSearchDecoder
      # @param model [ML::Transformer] Transformer model
      # @param tokenizer [Tokenizer] Tokenizer instance
      # @param beam_width [Integer] Number of beams to keep
      # @param max_length [Integer] Maximum generation length
      # @param length_penalty [Float] Length penalty factor (default: 1.0)
      def initialize(model:, tokenizer:, beam_width: 5, max_length: 50, length_penalty: 1.0)
        @model = model
        @tokenizer = tokenizer
        @beam_width = beam_width
        @max_length = max_length
        @length_penalty = length_penalty
      end

      # Generate text using beam search
      # @param input_text [String] Input text
      # @param max_new_tokens [Integer] Maximum number of tokens to generate
      # @param beam_width [Integer, nil] Override beam width
      # @param return_n_best [Integer] Return top N sequences
      # @return [Hash] Generated text and beam information
      def generate(input_text, max_new_tokens: nil, beam_width: nil, return_n_best: 1)
        max_new_tokens ||= @max_length
        beam_width ||= @beam_width

        # Tokenize input
        input_ids = @tokenizer.text_to_ids(input_text, add_special_tokens: true)
        src_ids = Numo::Int32.cast(input_ids)
        src_ids = src_ids.reshape(1, src_ids.size)

        # Encode source
        encoder_output = @model.encode(src_ids)

        # Initialize beams with BOS token
        # Beam: { tokens: [ids], score: log_prob, finished: bool }
        beams = [{
          tokens: [Tokenizer::BOS_ID],
          score: 0.0,
          finished: false
        }]

        max_new_tokens.times do
          break if beams.all? { |beam| beam[:finished] }

          candidates = []

          beams.each do |beam|
            next if beam[:finished]

            # Convert tokens to tensor
            tgt_tensor = Numo::Int32.cast(beam[:tokens])
            tgt_tensor = tgt_tensor.reshape(1, tgt_tensor.size)

            # Create look-ahead mask
            tgt_mask = ML::Decoder.create_look_ahead_mask(beam[:tokens].length)

            # Decode
            logits = @model.decode(tgt_tensor, encoder_output, tgt_mask: tgt_mask)

            # Get last token's logits
            last_logits = logits[0, -1, true]

            # Convert to log probabilities
            log_probs = log_softmax(last_logits)

            # Get top beam_width candidates
            top_indices = get_top_k_indices(log_probs, beam_width)

            # Create new candidates
            top_indices.each do |idx|
              new_tokens = beam[:tokens] + [idx]
              new_score = beam[:score] + log_probs[idx]

              # Apply length penalty: score / (length^penalty)
              length = new_tokens.length - 1 # Exclude BOS
              penalized_score = new_score / (length ** @length_penalty)

              candidates << {
                tokens: new_tokens,
                score: penalized_score,
                raw_score: new_score,
                finished: idx == Tokenizer::EOS_ID
              }
            end
          end

          # Select top beam_width candidates
          beams = candidates.sort_by { |c| -c[:score] }.take(beam_width)
        end

        # Sort by score and return top N
        best_beams = beams.sort_by { |b| -b[:score] }.take(return_n_best)

        # Format results
        results = best_beams.map do |beam|
          generated_ids = beam[:tokens][1..-1] # Remove BOS
          generated_ids = generated_ids[0...-1] if beam[:finished] # Remove EOS if finished

          {
            text: @tokenizer.ids_to_text(generated_ids),
            tokens: generated_ids.map { |id| @tokenizer.id2word[id] },
            score: beam[:score],
            raw_score: beam[:raw_score],
            finished: beam[:finished]
          }
        end

        {
          input_text: input_text,
          best_result: results.first,
          all_results: results,
          beam_width: beam_width,
          length_penalty: @length_penalty
        }
      end

      private

      def log_softmax(x)
        # log(softmax(x)) = x - log(sum(exp(x)))
        log_sum_exp = Math.log(Numo::NMath.exp(x - x.max).sum) + x.max
        x - log_sum_exp
      end

      def get_top_k_indices(arr, k)
        arr.to_a.each_with_index.sort_by { |v, _| -v }.take(k).map(&:last)
      end
    end
  end
end
