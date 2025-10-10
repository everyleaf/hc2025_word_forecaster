# frozen_string_literal: true

require 'numo/narray'

module ML
  # Utility module for neural network operations
  module NNUtils
    # Softmax function
    # @param x [Numo::DFloat] Input array
    # @param axis [Integer] Axis along which to apply softmax
    # @return [Numo::DFloat] Softmax output
    def self.softmax(x, axis: -1)
      # Subtract max for numerical stability
      x_max = x.max(axis: axis, keepdims: true)
      exp_x = Numo::NMath.exp(x - x_max)
      sum_exp_x = exp_x.sum(axis: axis, keepdims: true)
      exp_x / sum_exp_x
    end

    # Xavier/Glorot initialization
    # @param shape [Array<Integer>] Shape of the weight matrix
    # @return [Numo::DFloat] Initialized weights
    def self.xavier_init(shape)
      fan_in = shape[0]
      fan_out = shape[1]
      limit = Math.sqrt(6.0 / (fan_in + fan_out))
      Numo::DFloat.new(*shape).rand(-limit, limit)
    end

    # Layer normalization
    # @param x [Numo::DFloat] Input
    # @param eps [Float] Small constant for numerical stability
    # @return [Numo::DFloat] Normalized output
    def self.layer_norm(x, eps: 1e-6)
      mean = x.mean(axis: -1, keepdims: true)
      variance = ((x - mean) ** 2).mean(axis: -1, keepdims: true)
      (x - mean) / Numo::NMath.sqrt(variance + eps)
    end
  end

  # Scaled Dot-Product Attention
  # Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
  class ScaledDotProductAttention
    attr_reader :dropout_rate

    # @param dropout_rate [Float] Dropout rate (0.0 to 1.0)
    def initialize(dropout_rate: 0.0)
      @dropout_rate = dropout_rate
    end

    # Forward pass
    # @param query [Numo::DFloat] Query matrix (batch_size, seq_len, d_k)
    # @param key [Numo::DFloat] Key matrix (batch_size, seq_len, d_k)
    # @param value [Numo::DFloat] Value matrix (batch_size, seq_len, d_v)
    # @param mask [Numo::DFloat, nil] Attention mask (optional)
    # @return [Array<Numo::DFloat, Numo::DFloat>] (output, attention_weights)
    def forward(query, key, value, mask: nil)
      # Get dimensions
      d_k = query.shape[-1]

      # Calculate attention scores: QK^T / sqrt(d_k)
      # query: (batch, seq_len, d_k)
      # key.transpose: (batch, d_k, seq_len)
      # scores: (batch, seq_len, seq_len)
      scores = matmul_3d(query, transpose_last_two_dims(key))
      scores = scores / Math.sqrt(d_k)

      # Apply mask if provided
      if mask
        # Set masked positions to large negative value
        scores = scores + (mask * -1e9)
      end

      # Apply softmax to get attention weights
      attention_weights = NNUtils.softmax(scores, axis: -1)

      # Apply dropout if training
      if @dropout_rate > 0.0
        attention_weights = apply_dropout(attention_weights, @dropout_rate)
      end

      # Apply attention weights to values
      # attention_weights: (batch, seq_len, seq_len)
      # value: (batch, seq_len, d_v)
      # output: (batch, seq_len, d_v)
      output = matmul_3d(attention_weights, value)

      [output, attention_weights]
    end

    private

    # Matrix multiplication for 3D tensors (batch matrix multiplication)
    # @param a [Numo::DFloat] (batch, m, n)
    # @param b [Numo::DFloat] (batch, n, p)
    # @return [Numo::DFloat] (batch, m, p)
    def matmul_3d(a, b)
      batch_size = a.shape[0]
      m = a.shape[1]
      p = b.shape[2]

      result = Numo::DFloat.zeros(batch_size, m, p)
      batch_size.times do |i|
        result[i, true, true] = a[i, true, true].dot(b[i, true, true])
      end
      result
    end

    # Transpose last two dimensions
    # @param tensor [Numo::DFloat] (batch, m, n)
    # @return [Numo::DFloat] (batch, n, m)
    def transpose_last_two_dims(tensor)
      shape = tensor.shape
      batch_size = shape[0]
      m = shape[1]
      n = shape[2]

      result = Numo::DFloat.zeros(batch_size, n, m)
      batch_size.times do |i|
        result[i, true, true] = tensor[i, true, true].transpose
      end
      result
    end

    # Apply dropout (simplified - just for demonstration)
    # @param x [Numo::DFloat] Input
    # @param rate [Float] Dropout rate
    # @return [Numo::DFloat] Output with dropout applied
    def apply_dropout(x, rate)
      # In training mode, randomly drop elements
      # For simplicity, we're not implementing full dropout here
      # In production, you'd use a proper dropout implementation
      x
    end
  end

  # Multi-Head Attention
  class MultiHeadAttention
    attr_reader :d_model, :num_heads, :d_k, :d_v
    attr_accessor :wq, :wk, :wv, :wo

    # @param d_model [Integer] Model dimension
    # @param num_heads [Integer] Number of attention heads
    # @param dropout_rate [Float] Dropout rate
    def initialize(d_model:, num_heads:, dropout_rate: 0.0)
      raise ArgumentError, 'd_model must be divisible by num_heads' unless d_model % num_heads == 0

      @d_model = d_model
      @num_heads = num_heads
      @d_k = d_model / num_heads
      @d_v = d_model / num_heads
      @dropout_rate = dropout_rate

      # Initialize weight matrices
      initialize_weights

      # Scaled dot-product attention
      @attention = ScaledDotProductAttention.new(dropout_rate: dropout_rate)
    end

    # Forward pass
    # @param query [Numo::DFloat] Query (batch_size, seq_len, d_model)
    # @param key [Numo::DFloat] Key (batch_size, seq_len, d_model)
    # @param value [Numo::DFloat] Value (batch_size, seq_len, d_model)
    # @param mask [Numo::DFloat, nil] Attention mask (optional)
    # @return [Array<Numo::DFloat, Numo::DFloat>] (output, attention_weights)
    def forward(query, key, value, mask: nil)
      batch_size = query.shape[0]
      seq_len = query.shape[1]

      # Linear projections: (batch, seq_len, d_model) -> (batch, seq_len, d_model)
      q = linear_transform(query, @wq)
      k = linear_transform(key, @wk)
      v = linear_transform(value, @wv)

      # Split into multiple heads: (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
      q = split_heads(q, batch_size, seq_len)
      k = split_heads(k, batch_size, seq_len)
      v = split_heads(v, batch_size, seq_len)

      # Apply attention for each head
      # For simplicity, we'll process heads sequentially
      attended_values = []
      attention_weights_all = []

      @num_heads.times do |h|
        q_h = q[true, h, true, true]
        k_h = k[true, h, true, true]
        v_h = v[true, h, true, true]

        attended, attn_weights = @attention.forward(q_h, k_h, v_h, mask: mask)
        attended_values << attended
        attention_weights_all << attn_weights
      end

      # Concatenate heads: (batch, num_heads, seq_len, d_v) -> (batch, seq_len, d_model)
      output = combine_heads(attended_values, batch_size, seq_len)

      # Final linear transformation
      output = linear_transform(output, @wo)

      [output, attention_weights_all]
    end

    private

    def initialize_weights
      # Weight matrices for Q, K, V projections and output
      @wq = NNUtils.xavier_init([@d_model, @d_model])
      @wk = NNUtils.xavier_init([@d_model, @d_model])
      @wv = NNUtils.xavier_init([@d_model, @d_model])
      @wo = NNUtils.xavier_init([@d_model, @d_model])
    end

    # Linear transformation: x @ W
    # @param x [Numo::DFloat] (batch, seq_len, d_in)
    # @param w [Numo::DFloat] (d_in, d_out)
    # @return [Numo::DFloat] (batch, seq_len, d_out)
    def linear_transform(x, w)
      batch_size = x.shape[0]
      seq_len = x.shape[1]
      d_out = w.shape[1]

      result = Numo::DFloat.zeros(batch_size, seq_len, d_out)
      batch_size.times do |b|
        result[b, true, true] = x[b, true, true].dot(w)
      end
      result
    end

    # Split into multiple heads
    # @param x [Numo::DFloat] (batch, seq_len, d_model)
    # @param batch_size [Integer]
    # @param seq_len [Integer]
    # @return [Numo::DFloat] (batch, num_heads, seq_len, d_k)
    def split_heads(x, batch_size, seq_len)
      # Reshape: (batch, seq_len, d_model) -> (batch, seq_len, num_heads, d_k)
      reshaped = x.reshape(batch_size, seq_len, @num_heads, @d_k)

      # Transpose: (batch, seq_len, num_heads, d_k) -> (batch, num_heads, seq_len, d_k)
      result = Numo::DFloat.zeros(batch_size, @num_heads, seq_len, @d_k)
      batch_size.times do |b|
        @num_heads.times do |h|
          result[b, h, true, true] = reshaped[b, true, h, true]
        end
      end
      result
    end

    # Combine multiple heads
    # @param heads [Array<Numo::DFloat>] Array of attended values from each head
    # @param batch_size [Integer]
    # @param seq_len [Integer]
    # @return [Numo::DFloat] (batch, seq_len, d_model)
    def combine_heads(heads, batch_size, seq_len)
      result = Numo::DFloat.zeros(batch_size, seq_len, @d_model)

      batch_size.times do |b|
        seq_len.times do |s|
          # Concatenate all heads for this position
          concat = []
          heads.each do |head|
            concat.concat(head[b, s, true].to_a)
          end
          result[b, s, true] = Numo::DFloat.cast(concat)
        end
      end

      result
    end
  end
end
