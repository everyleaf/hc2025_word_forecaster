# frozen_string_literal: true

require 'numo/narray'
require_relative 'attention'
require_relative 'encoder'

module ML
  # Decoder Layer
  # Consists of:
  # 1. Masked Multi-Head Self-Attention
  # 2. Multi-Head Encoder-Decoder Attention
  # 3. Feed-Forward Network
  # with residual connections and layer normalization
  class DecoderLayer
    attr_reader :self_attention, :encoder_decoder_attention, :feed_forward, :d_model

    # @param d_model [Integer] Model dimension
    # @param num_heads [Integer] Number of attention heads
    # @param d_ff [Integer] Feed-forward dimension
    # @param dropout_rate [Float] Dropout rate
    def initialize(d_model:, num_heads:, d_ff:, dropout_rate: 0.1)
      @d_model = d_model

      # Masked self-attention (decoder looks at its own previous outputs)
      @self_attention = MultiHeadAttention.new(
        d_model: d_model,
        num_heads: num_heads,
        dropout_rate: dropout_rate
      )

      # Encoder-decoder attention (decoder attends to encoder output)
      @encoder_decoder_attention = MultiHeadAttention.new(
        d_model: d_model,
        num_heads: num_heads,
        dropout_rate: dropout_rate
      )

      # Feed-forward network
      @feed_forward = FeedForward.new(
        d_model: d_model,
        d_ff: d_ff,
        dropout_rate: dropout_rate
      )

      @dropout_rate = dropout_rate

      # Layer normalization parameters for 3 sub-layers
      @ln1_gamma = Numo::DFloat.ones(d_model)
      @ln1_beta = Numo::DFloat.zeros(d_model)
      @ln2_gamma = Numo::DFloat.ones(d_model)
      @ln2_beta = Numo::DFloat.zeros(d_model)
      @ln3_gamma = Numo::DFloat.ones(d_model)
      @ln3_beta = Numo::DFloat.zeros(d_model)
    end

    # Forward pass
    # @param x [Numo::DFloat] Decoder input (batch_size, target_seq_len, d_model)
    # @param encoder_output [Numo::DFloat] Encoder output (batch_size, source_seq_len, d_model)
    # @param target_mask [Numo::DFloat, nil] Look-ahead mask for decoder self-attention
    # @param source_mask [Numo::DFloat, nil] Padding mask for encoder-decoder attention
    # @return [Numo::DFloat] Decoder layer output (batch_size, target_seq_len, d_model)
    def forward(x, encoder_output, target_mask: nil, source_mask: nil)
      # 1. Masked Multi-Head Self-Attention
      # Decoder attends to its own previous positions (with look-ahead mask)
      self_attn_output, _ = @self_attention.forward(x, x, x, mask: target_mask)

      # Add & Norm
      x = layer_norm(x + self_attn_output, @ln1_gamma, @ln1_beta)

      # 2. Multi-Head Encoder-Decoder Attention
      # Decoder attends to encoder output
      # Query from decoder, Key and Value from encoder
      enc_dec_attn_output, _ = @encoder_decoder_attention.forward(
        x, encoder_output, encoder_output, mask: source_mask
      )

      # Add & Norm
      x = layer_norm(x + enc_dec_attn_output, @ln2_gamma, @ln2_beta)

      # 3. Feed-Forward Network
      ff_output = @feed_forward.forward(x)

      # Add & Norm
      x = layer_norm(x + ff_output, @ln3_gamma, @ln3_beta)

      x
    end

    private

    # Layer normalization with learnable parameters
    # @param x [Numo::DFloat] Input
    # @param gamma [Numo::DFloat] Scale parameter
    # @param beta [Numo::DFloat] Shift parameter
    # @return [Numo::DFloat] Normalized output
    def layer_norm(x, gamma, beta, eps: 1e-6)
      batch_size = x.shape[0]
      seq_len = x.shape[1]

      normalized = Numo::DFloat.zeros(batch_size, seq_len, @d_model)

      batch_size.times do |b|
        seq_len.times do |s|
          # Normalize across d_model dimension
          values = x[b, s, true]
          mean = values.mean
          variance = ((values - mean) ** 2).mean

          norm_values = (values - mean) / Math.sqrt(variance + eps)
          normalized[b, s, true] = gamma * norm_values + beta
        end
      end

      normalized
    end
  end

  # Decoder
  # Stack of N DecoderLayers
  class Decoder
    attr_reader :layers, :num_layers, :d_model

    # @param num_layers [Integer] Number of decoder layers
    # @param d_model [Integer] Model dimension
    # @param num_heads [Integer] Number of attention heads
    # @param d_ff [Integer] Feed-forward dimension
    # @param max_len [Integer] Maximum sequence length
    # @param dropout_rate [Float] Dropout rate
    def initialize(num_layers:, d_model:, num_heads:, d_ff:, max_len: 5000, dropout_rate: 0.1)
      @num_layers = num_layers
      @d_model = d_model

      # Positional encoding
      @pos_encoding = PositionalEncoding.new(d_model: d_model, max_len: max_len)

      # Stack of decoder layers
      @layers = []
      num_layers.times do
        @layers << DecoderLayer.new(
          d_model: d_model,
          num_heads: num_heads,
          d_ff: d_ff,
          dropout_rate: dropout_rate
        )
      end

      # Final layer normalization
      @ln_gamma = Numo::DFloat.ones(d_model)
      @ln_beta = Numo::DFloat.zeros(d_model)
    end

    # Forward pass
    # @param x [Numo::DFloat] Decoder input embeddings (batch_size, target_seq_len, d_model)
    # @param encoder_output [Numo::DFloat] Encoder output (batch_size, source_seq_len, d_model)
    # @param target_mask [Numo::DFloat, nil] Look-ahead mask for decoder self-attention
    # @param source_mask [Numo::DFloat, nil] Padding mask for encoder-decoder attention
    # @return [Numo::DFloat] Decoder output (batch_size, target_seq_len, d_model)
    def forward(x, encoder_output, target_mask: nil, source_mask: nil)
      # Add positional encoding
      x = @pos_encoding.forward(x)

      # Pass through each decoder layer
      @layers.each do |layer|
        x = layer.forward(x, encoder_output, target_mask: target_mask, source_mask: source_mask)
      end

      # Final layer normalization
      x = final_layer_norm(x)

      x
    end

    # Create look-ahead mask to prevent decoder from seeing future tokens
    # @param size [Integer] Sequence length
    # @return [Numo::DFloat] Look-ahead mask (size, size)
    def self.create_look_ahead_mask(size)
      # Lower triangular matrix (1s below diagonal, 0s above)
      mask = Numo::DFloat.zeros(size, size)
      size.times do |i|
        (i + 1).times do |j|
          mask[i, j] = 1.0
        end
      end

      # Convert to attention mask format (0 for attend, -inf for mask)
      # We'll use 0 for positions we can attend to, 1 for positions we can't
      inverse_mask = Numo::DFloat.zeros(size, size)
      size.times do |i|
        size.times do |j|
          inverse_mask[i, j] = mask[i, j] == 0.0 ? 1.0 : 0.0
        end
      end

      inverse_mask
    end

    # Create padding mask to prevent attention to padding tokens
    # @param seq [Numo::Int32] Sequence with padding (batch_size, seq_len)
    # @param pad_id [Integer] Padding token ID
    # @return [Numo::DFloat] Padding mask
    def self.create_padding_mask(seq, pad_id: 0)
      # Create mask where padding positions are 1, others are 0
      batch_size = seq.shape[0]
      seq_len = seq.shape[1]

      mask = Numo::DFloat.zeros(batch_size, 1, 1, seq_len)

      batch_size.times do |b|
        seq_len.times do |s|
          mask[b, 0, 0, s] = seq[b, s] == pad_id ? 1.0 : 0.0
        end
      end

      mask
    end

    private

    def final_layer_norm(x, eps: 1e-6)
      batch_size = x.shape[0]
      seq_len = x.shape[1]

      normalized = Numo::DFloat.zeros(batch_size, seq_len, @d_model)

      batch_size.times do |b|
        seq_len.times do |s|
          values = x[b, s, true]
          mean = values.mean
          variance = ((values - mean) ** 2).mean

          norm_values = (values - mean) / Math.sqrt(variance + eps)
          normalized[b, s, true] = @ln_gamma * norm_values + @ln_beta
        end
      end

      normalized
    end
  end
end
