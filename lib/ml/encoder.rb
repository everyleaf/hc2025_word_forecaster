# frozen_string_literal: true

require 'numo/narray'
require_relative 'attention'

module ML
  # Positional Encoding for Transformer
  # Adds positional information to embeddings using sin/cos functions
  class PositionalEncoding
    attr_reader :max_len, :d_model, :encoding

    # @param d_model [Integer] Model dimension
    # @param max_len [Integer] Maximum sequence length
    def initialize(d_model:, max_len: 5000)
      @d_model = d_model
      @max_len = max_len
      @encoding = compute_encoding
    end

    # Add positional encoding to input
    # @param x [Numo::DFloat] Input embeddings (batch_size, seq_len, d_model)
    # @return [Numo::DFloat] Input with positional encoding added
    def forward(x)
      batch_size = x.shape[0]
      seq_len = x.shape[1]

      # Get positional encoding for the sequence length
      pos_enc = @encoding[0...seq_len, true]

      # Add to input (broadcast across batch)
      batch_size.times do |b|
        x[b, true, true] = x[b, true, true] + pos_enc
      end

      x
    end

    private

    def compute_encoding
      # Create positional encoding matrix
      pe = Numo::DFloat.zeros(@max_len, @d_model)

      # Position indices
      position = Numo::DFloat.new(@max_len).seq

      # Dimension indices
      div_term = Numo::NMath.exp(
        Numo::DFloat.new(@d_model / 2).seq * (-Math.log(10000.0) / @d_model)
      )

      # Apply sin to even indices, cos to odd indices
      @max_len.times do |pos|
        (@d_model / 2).times do |i|
          pe[pos, 2 * i] = Math.sin(position[pos] * div_term[i])
          pe[pos, 2 * i + 1] = Math.cos(position[pos] * div_term[i])
        end
      end

      pe
    end
  end

  # Position-wise Feed-Forward Network
  # FFN(x) = max(0, xW1 + b1)W2 + b2
  class FeedForward
    attr_accessor :w1, :b1, :w2, :b2

    # @param d_model [Integer] Model dimension
    # @param d_ff [Integer] Feed-forward dimension (usually 4 * d_model)
    # @param dropout_rate [Float] Dropout rate
    def initialize(d_model:, d_ff:, dropout_rate: 0.1)
      @d_model = d_model
      @d_ff = d_ff
      @dropout_rate = dropout_rate

      # Initialize weights
      @w1 = NNUtils.xavier_init([@d_model, @d_ff])
      @b1 = Numo::DFloat.zeros(@d_ff)
      @w2 = NNUtils.xavier_init([@d_ff, @d_model])
      @b2 = Numo::DFloat.zeros(@d_model)
    end

    # Forward pass
    # @param x [Numo::DFloat] Input (batch_size, seq_len, d_model)
    # @return [Numo::DFloat] Output (batch_size, seq_len, d_model)
    def forward(x)
      batch_size = x.shape[0]
      seq_len = x.shape[1]

      # First linear transformation + ReLU
      # (batch, seq_len, d_model) @ (d_model, d_ff) -> (batch, seq_len, d_ff)
      hidden = Numo::DFloat.zeros(batch_size, seq_len, @d_ff)
      batch_size.times do |b|
        hidden[b, true, true] = x[b, true, true].dot(@w1) + @b1
      end

      # ReLU activation
      hidden = relu(hidden)

      # Second linear transformation
      # (batch, seq_len, d_ff) @ (d_ff, d_model) -> (batch, seq_len, d_model)
      output = Numo::DFloat.zeros(batch_size, seq_len, @d_model)
      batch_size.times do |b|
        output[b, true, true] = hidden[b, true, true].dot(@w2) + @b2
      end

      output
    end

    private

    def relu(x)
      x.class.maximum(x, 0)
    end
  end

  # Encoder Layer
  # Consists of Multi-Head Attention + Feed-Forward Network
  # with residual connections and layer normalization
  class EncoderLayer
    attr_reader :attention, :feed_forward, :d_model

    # @param d_model [Integer] Model dimension
    # @param num_heads [Integer] Number of attention heads
    # @param d_ff [Integer] Feed-forward dimension
    # @param dropout_rate [Float] Dropout rate
    def initialize(d_model:, num_heads:, d_ff:, dropout_rate: 0.1)
      @d_model = d_model
      @attention = MultiHeadAttention.new(
        d_model: d_model,
        num_heads: num_heads,
        dropout_rate: dropout_rate
      )
      @feed_forward = FeedForward.new(
        d_model: d_model,
        d_ff: d_ff,
        dropout_rate: dropout_rate
      )
      @dropout_rate = dropout_rate

      # Layer normalization parameters (gamma and beta)
      @ln1_gamma = Numo::DFloat.ones(d_model)
      @ln1_beta = Numo::DFloat.zeros(d_model)
      @ln2_gamma = Numo::DFloat.ones(d_model)
      @ln2_beta = Numo::DFloat.zeros(d_model)
    end

    # Forward pass
    # @param x [Numo::DFloat] Input (batch_size, seq_len, d_model)
    # @param mask [Numo::DFloat, nil] Attention mask (optional)
    # @return [Numo::DFloat] Output (batch_size, seq_len, d_model)
    def forward(x, mask: nil)
      # Multi-Head Self-Attention with residual connection
      attn_output, _ = @attention.forward(x, x, x, mask: mask)

      # Add & Norm
      x = layer_norm(x + attn_output, @ln1_gamma, @ln1_beta)

      # Feed-Forward with residual connection
      ff_output = @feed_forward.forward(x)

      # Add & Norm
      x = layer_norm(x + ff_output, @ln2_gamma, @ln2_beta)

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

  # Encoder
  # Stack of N EncoderLayers
  class Encoder
    attr_reader :layers, :num_layers, :d_model

    # @param num_layers [Integer] Number of encoder layers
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

      # Stack of encoder layers
      @layers = []
      num_layers.times do
        @layers << EncoderLayer.new(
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
    # @param x [Numo::DFloat] Input embeddings (batch_size, seq_len, d_model)
    # @param mask [Numo::DFloat, nil] Attention mask (optional)
    # @return [Numo::DFloat] Encoder output (batch_size, seq_len, d_model)
    def forward(x, mask: nil)
      # Add positional encoding
      x = @pos_encoding.forward(x)

      # Pass through each encoder layer
      @layers.each do |layer|
        x = layer.forward(x, mask: mask)
      end

      # Final layer normalization
      x = final_layer_norm(x)

      x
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
