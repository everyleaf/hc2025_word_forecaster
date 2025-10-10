# frozen_string_literal: true

require 'numo/narray'
require_relative 'encoder'
require_relative 'decoder'

module ML
  # Token Embedding Layer
  # Converts token IDs to dense vectors
  class TokenEmbedding
    attr_accessor :embedding_matrix
    attr_reader :vocab_size, :d_model

    # @param vocab_size [Integer] Size of vocabulary
    # @param d_model [Integer] Dimension of embeddings
    def initialize(vocab_size:, d_model:)
      @vocab_size = vocab_size
      @d_model = d_model

      # Initialize embedding matrix with small random values
      # Shape: (vocab_size, d_model)
      @embedding_matrix = initialize_embeddings
    end

    # Forward pass: convert token IDs to embeddings
    # @param token_ids [Numo::Int32] Token IDs (batch_size, seq_len)
    # @return [Numo::DFloat] Embeddings (batch_size, seq_len, d_model)
    def forward(token_ids)
      batch_size = token_ids.shape[0]
      seq_len = token_ids.shape[1]

      # Look up embeddings for each token
      embeddings = Numo::DFloat.zeros(batch_size, seq_len, @d_model)

      batch_size.times do |b|
        seq_len.times do |s|
          token_id = token_ids[b, s]
          # Get embedding vector for this token
          embeddings[b, s, true] = @embedding_matrix[token_id, true]
        end
      end

      # Scale embeddings by sqrt(d_model) as in original Transformer paper
      embeddings * Math.sqrt(@d_model)
    end

    # Load pre-trained embeddings
    # @param embeddings [Numo::DFloat] Pre-trained embeddings (vocab_size, d_model)
    def load_embeddings(embeddings)
      unless embeddings.shape == [@vocab_size, @d_model]
        raise ArgumentError, "Embedding shape mismatch: expected [#{@vocab_size}, #{@d_model}], got #{embeddings.shape}"
      end
      @embedding_matrix = embeddings
    end

    private

    def initialize_embeddings
      # Xavier/Glorot initialization
      limit = Math.sqrt(6.0 / (@vocab_size + @d_model))
      Numo::DFloat.new(@vocab_size, @d_model).rand(-limit, limit)
    end
  end

  # Output Layer
  # Converts model output to vocabulary logits
  class OutputLayer
    attr_accessor :weight
    attr_reader :vocab_size, :d_model

    # @param vocab_size [Integer] Size of vocabulary
    # @param d_model [Integer] Model dimension
    # @param share_embeddings [Boolean] Whether to share weights with embedding layer
    def initialize(vocab_size:, d_model:, share_embeddings: false)
      @vocab_size = vocab_size
      @d_model = d_model
      @share_embeddings = share_embeddings

      # Initialize weight matrix
      # Shape: (d_model, vocab_size)
      @weight = initialize_weights unless share_embeddings
    end

    # Forward pass: convert hidden states to vocabulary logits
    # @param x [Numo::DFloat] Hidden states (batch_size, seq_len, d_model)
    # @return [Numo::DFloat] Logits (batch_size, seq_len, vocab_size)
    def forward(x)
      batch_size = x.shape[0]
      seq_len = x.shape[1]

      # Linear transformation: x @ W
      # (batch, seq_len, d_model) @ (d_model, vocab_size) -> (batch, seq_len, vocab_size)
      logits = Numo::DFloat.zeros(batch_size, seq_len, @vocab_size)

      batch_size.times do |b|
        logits[b, true, true] = x[b, true, true].dot(@weight)
      end

      logits
    end

    # Share weights with embedding layer (weight tying)
    # @param embedding_layer [TokenEmbedding] Embedding layer to share weights with
    def tie_weights(embedding_layer)
      unless embedding_layer.vocab_size == @vocab_size && embedding_layer.d_model == @d_model
        raise ArgumentError, 'Embedding layer dimensions do not match'
      end

      # Transpose embedding matrix: (vocab_size, d_model) -> (d_model, vocab_size)
      @weight = embedding_layer.embedding_matrix.transpose
      @share_embeddings = true
    end

    # Apply softmax to get probabilities
    # @param logits [Numo::DFloat] Logits (batch_size, seq_len, vocab_size)
    # @param temperature [Float] Temperature for sampling (default: 1.0)
    # @return [Numo::DFloat] Probabilities (batch_size, seq_len, vocab_size)
    def softmax(logits, temperature: 1.0)
      # Apply temperature scaling
      scaled_logits = logits / temperature

      batch_size = scaled_logits.shape[0]
      seq_len = scaled_logits.shape[1]

      probs = Numo::DFloat.zeros(batch_size, seq_len, @vocab_size)

      batch_size.times do |b|
        seq_len.times do |s|
          probs[b, s, true] = NNUtils.softmax(scaled_logits[b, s, true], axis: 0)
        end
      end

      probs
    end

    private

    def initialize_weights
      # Xavier/Glorot initialization
      limit = Math.sqrt(6.0 / (@d_model + @vocab_size))
      Numo::DFloat.new(@d_model, @vocab_size).rand(-limit, limit)
    end
  end

  # Transformer Model
  # Combines Encoder and Decoder with embedding and output layers
  class Transformer
    attr_reader :encoder, :decoder, :src_embedding, :tgt_embedding, :output_layer
    attr_reader :config

    # @param vocab_size [Integer] Size of vocabulary
    # @param d_model [Integer] Model dimension
    # @param num_heads [Integer] Number of attention heads
    # @param num_encoder_layers [Integer] Number of encoder layers
    # @param num_decoder_layers [Integer] Number of decoder layers
    # @param d_ff [Integer] Feed-forward dimension
    # @param max_len [Integer] Maximum sequence length
    # @param dropout_rate [Float] Dropout rate
    # @param share_embeddings [Boolean] Share source and target embeddings
    # @param tie_weights [Boolean] Tie embedding and output weights
    def initialize(
      vocab_size:,
      d_model: 512,
      num_heads: 8,
      num_encoder_layers: 6,
      num_decoder_layers: 6,
      d_ff: 2048,
      max_len: 5000,
      dropout_rate: 0.1,
      share_embeddings: true,
      tie_weights: true
    )
      @config = {
        vocab_size: vocab_size,
        d_model: d_model,
        num_heads: num_heads,
        num_encoder_layers: num_encoder_layers,
        num_decoder_layers: num_decoder_layers,
        d_ff: d_ff,
        max_len: max_len,
        dropout_rate: dropout_rate,
        share_embeddings: share_embeddings,
        tie_weights: tie_weights
      }

      # Embedding layers
      @src_embedding = TokenEmbedding.new(vocab_size: vocab_size, d_model: d_model)

      if share_embeddings
        @tgt_embedding = @src_embedding
      else
        @tgt_embedding = TokenEmbedding.new(vocab_size: vocab_size, d_model: d_model)
      end

      # Encoder
      @encoder = Encoder.new(
        num_layers: num_encoder_layers,
        d_model: d_model,
        num_heads: num_heads,
        d_ff: d_ff,
        max_len: max_len,
        dropout_rate: dropout_rate
      )

      # Decoder
      @decoder = Decoder.new(
        num_layers: num_decoder_layers,
        d_model: d_model,
        num_heads: num_heads,
        d_ff: d_ff,
        max_len: max_len,
        dropout_rate: dropout_rate
      )

      # Output layer
      @output_layer = OutputLayer.new(
        vocab_size: vocab_size,
        d_model: d_model,
        share_embeddings: tie_weights
      )

      # Tie weights if specified
      @output_layer.tie_weights(@tgt_embedding) if tie_weights
    end

    # Forward pass
    # @param src_ids [Numo::Int32] Source token IDs (batch_size, src_seq_len)
    # @param tgt_ids [Numo::Int32] Target token IDs (batch_size, tgt_seq_len)
    # @param src_mask [Numo::DFloat, nil] Source mask (optional)
    # @param tgt_mask [Numo::DFloat, nil] Target mask (optional)
    # @return [Numo::DFloat] Logits (batch_size, tgt_seq_len, vocab_size)
    def forward(src_ids, tgt_ids, src_mask: nil, tgt_mask: nil)
      # 1. Embed source tokens
      src_embeddings = @src_embedding.forward(src_ids)

      # 2. Encode source
      encoder_output = @encoder.forward(src_embeddings, mask: src_mask)

      # 3. Embed target tokens
      tgt_embeddings = @tgt_embedding.forward(tgt_ids)

      # 4. Decode
      decoder_output = @decoder.forward(
        tgt_embeddings,
        encoder_output,
        target_mask: tgt_mask,
        source_mask: src_mask
      )

      # 5. Project to vocabulary
      logits = @output_layer.forward(decoder_output)

      logits
    end

    # Encode source sequence
    # @param src_ids [Numo::Int32] Source token IDs (batch_size, src_seq_len)
    # @param src_mask [Numo::DFloat, nil] Source mask (optional)
    # @return [Numo::DFloat] Encoder output (batch_size, src_seq_len, d_model)
    def encode(src_ids, src_mask: nil)
      src_embeddings = @src_embedding.forward(src_ids)
      @encoder.forward(src_embeddings, mask: src_mask)
    end

    # Decode one step (for inference)
    # @param tgt_ids [Numo::Int32] Target token IDs (batch_size, tgt_seq_len)
    # @param encoder_output [Numo::DFloat] Encoder output (batch_size, src_seq_len, d_model)
    # @param tgt_mask [Numo::DFloat, nil] Target mask (optional)
    # @param src_mask [Numo::DFloat, nil] Source mask (optional)
    # @return [Numo::DFloat] Logits (batch_size, tgt_seq_len, vocab_size)
    def decode(tgt_ids, encoder_output, tgt_mask: nil, src_mask: nil)
      tgt_embeddings = @tgt_embedding.forward(tgt_ids)
      decoder_output = @decoder.forward(
        tgt_embeddings,
        encoder_output,
        target_mask: tgt_mask,
        source_mask: src_mask
      )
      @output_layer.forward(decoder_output)
    end

    # Get probability distribution for next token
    # @param logits [Numo::DFloat] Logits (batch_size, seq_len, vocab_size)
    # @param temperature [Float] Temperature for sampling
    # @return [Numo::DFloat] Probabilities (batch_size, seq_len, vocab_size)
    def get_probabilities(logits, temperature: 1.0)
      @output_layer.softmax(logits, temperature: temperature)
    end

    # Get model summary
    # @return [Hash] Model configuration and parameter count
    def summary
      {
        config: @config,
        parameters: {
          src_embedding: @src_embedding.vocab_size * @src_embedding.d_model,
          tgt_embedding: @config[:share_embeddings] ? 0 : @tgt_embedding.vocab_size * @tgt_embedding.d_model,
          encoder_layers: @config[:num_encoder_layers],
          decoder_layers: @config[:num_decoder_layers],
          output_layer: @config[:tie_weights] ? 0 : @output_layer.d_model * @output_layer.vocab_size
        }
      }
    end
  end
end
