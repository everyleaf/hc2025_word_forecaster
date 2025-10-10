# frozen_string_literal: true

require 'numo/narray'
require_relative 'attention'

module ML
  # Loss Functions for Training
  module LossFunctions
    # Cross Entropy Loss for classification
    # L = -sum(y_true * log(y_pred))
    class CrossEntropyLoss
      # Compute cross entropy loss
      # @param predictions [Numo::DFloat] Predicted probabilities (batch_size, vocab_size)
      # @param targets [Numo::Int32] Target token IDs (batch_size)
      # @param ignore_index [Integer, nil] Index to ignore (e.g., padding)
      # @return [Float] Average loss
      def self.compute(predictions, targets, ignore_index: nil)
        batch_size = predictions.shape[0]
        vocab_size = predictions.shape[1]

        total_loss = 0.0
        valid_samples = 0

        batch_size.times do |i|
          target_id = targets[i]

          # Skip if this is the ignore index (padding)
          next if ignore_index && target_id == ignore_index

          # Get predicted probability for the target token
          # Add small epsilon to avoid log(0)
          pred_prob = [predictions[i, target_id], 1e-10].max

          # Cross entropy: -log(p)
          loss = -Math.log(pred_prob)
          total_loss += loss
          valid_samples += 1
        end

        # Return average loss
        valid_samples > 0 ? total_loss / valid_samples : 0.0
      end

      # Compute cross entropy loss with logits (before softmax)
      # @param logits [Numo::DFloat] Raw scores (batch_size, vocab_size)
      # @param targets [Numo::Int32] Target token IDs (batch_size)
      # @param ignore_index [Integer, nil] Index to ignore
      # @return [Float] Average loss
      def self.compute_from_logits(logits, targets, ignore_index: nil)
        # Apply softmax to get probabilities
        predictions = NNUtils.softmax(logits, axis: -1)
        compute(predictions, targets, ignore_index: ignore_index)
      end

      # Compute gradient of cross entropy loss
      # Simple gradient for softmax + cross entropy
      # @param predictions [Numo::DFloat] Predicted probabilities (batch_size, vocab_size)
      # @param targets [Numo::Int32] Target token IDs (batch_size)
      # @return [Numo::DFloat] Gradient (batch_size, vocab_size)
      def self.gradient(predictions, targets)
        batch_size = predictions.shape[0]
        vocab_size = predictions.shape[1]

        # Initialize gradient
        grad = predictions.dup

        # For cross entropy + softmax, gradient is: p - y
        # where p is predicted probability, y is one-hot target
        batch_size.times do |i|
          target_id = targets[i]
          grad[i, target_id] -= 1.0
        end

        # Average over batch
        grad / batch_size
      end
    end
  end

  # Optimizers for parameter updates
  module Optimizers
    # Stochastic Gradient Descent optimizer
    class SGD
      attr_reader :learning_rate, :momentum

      # @param learning_rate [Float] Learning rate (default: 0.01)
      # @param momentum [Float] Momentum factor (default: 0.0)
      def initialize(learning_rate: 0.01, momentum: 0.0)
        @learning_rate = learning_rate
        @momentum = momentum
        @velocities = {}
      end

      # Update parameters
      # @param params [Hash] Parameters hash {name => Numo::DFloat}
      # @param gradients [Hash] Gradients hash {name => Numo::DFloat}
      def update(params, gradients)
        gradients.each do |name, grad|
          next unless params.key?(name)

          # Initialize velocity if needed
          @velocities[name] ||= Numo::DFloat.zeros(*params[name].shape)

          # Momentum update: v = momentum * v - lr * grad
          @velocities[name] = @momentum * @velocities[name] - @learning_rate * grad

          # Update parameters: params = params + v
          params[name] = params[name] + @velocities[name]
        end
      end

      # Reset optimizer state
      def reset
        @velocities.clear
      end
    end

    # Adam optimizer (Adaptive Moment Estimation)
    class Adam
      attr_reader :learning_rate, :beta1, :beta2, :epsilon

      # @param learning_rate [Float] Learning rate (default: 0.001)
      # @param beta1 [Float] Exponential decay rate for first moment (default: 0.9)
      # @param beta2 [Float] Exponential decay rate for second moment (default: 0.999)
      # @param epsilon [Float] Small constant for numerical stability (default: 1e-8)
      def initialize(learning_rate: 0.001, beta1: 0.9, beta2: 0.999, epsilon: 1e-8)
        @learning_rate = learning_rate
        @beta1 = beta1
        @beta2 = beta2
        @epsilon = epsilon
        @m = {}  # First moment estimates
        @v = {}  # Second moment estimates
        @t = 0   # Time step
      end

      # Update parameters
      # @param params [Hash] Parameters hash {name => Numo::DFloat}
      # @param gradients [Hash] Gradients hash {name => Numo::DFloat}
      def update(params, gradients)
        @t += 1

        gradients.each do |name, grad|
          next unless params.key?(name)

          # Initialize moments if needed
          @m[name] ||= Numo::DFloat.zeros(*params[name].shape)
          @v[name] ||= Numo::DFloat.zeros(*params[name].shape)

          # Update biased first moment estimate: m = beta1 * m + (1 - beta1) * grad
          @m[name] = @beta1 * @m[name] + (1 - @beta1) * grad

          # Update biased second moment estimate: v = beta2 * v + (1 - beta2) * grad^2
          @v[name] = @beta2 * @v[name] + (1 - @beta2) * (grad ** 2)

          # Compute bias-corrected first moment
          m_hat = @m[name] / (1 - @beta1 ** @t)

          # Compute bias-corrected second moment
          v_hat = @v[name] / (1 - @beta2 ** @t)

          # Update parameters: params = params - lr * m_hat / (sqrt(v_hat) + epsilon)
          params[name] = params[name] - @learning_rate * m_hat / (Numo::NMath.sqrt(v_hat) + @epsilon)
        end
      end

      # Reset optimizer state
      def reset
        @m.clear
        @v.clear
        @t = 0
      end
    end
  end

  # Training utilities and helpers
  class Trainer
    attr_reader :model, :optimizer, :loss_function
    attr_accessor :current_epoch, :history

    # @param model [Object] Model to train
    # @param optimizer [Optimizers::SGD, Optimizers::Adam] Optimizer
    # @param loss_function [LossFunctions::CrossEntropyLoss] Loss function
    def initialize(model:, optimizer:, loss_function: LossFunctions::CrossEntropyLoss)
      @model = model
      @optimizer = optimizer
      @loss_function = loss_function
      @current_epoch = 0
      @history = {
        'train_loss' => [],
        'val_loss' => []
      }
    end

    # Train for one epoch
    # @param train_data [Array<Hash>] Training data [{input:, target:}, ...]
    # @param batch_size [Integer] Batch size
    # @param shuffle [Boolean] Whether to shuffle data
    # @return [Float] Average training loss
    def train_epoch(train_data, batch_size: 32, shuffle: true)
      # Shuffle data if needed
      data = shuffle ? train_data.shuffle : train_data

      total_loss = 0.0
      num_batches = 0

      # Process in batches
      data.each_slice(batch_size) do |batch|
        batch_loss = train_batch(batch)
        total_loss += batch_loss
        num_batches += 1
      end

      avg_loss = num_batches > 0 ? total_loss / num_batches : 0.0
      @history['train_loss'] << avg_loss
      @current_epoch += 1

      avg_loss
    end

    # Train on a single batch
    # @param batch [Array<Hash>] Batch data [{src_ids:, tgt_ids:, target:}, ...]
    # @return [Float] Batch loss
    def train_batch(batch)
      # Check if batch has Transformer-specific format (src_ids, tgt_ids)
      if batch.first.key?(:src_ids) && batch.first.key?(:tgt_ids)
        # Transformer format: prepare source and target sequences
        batch_size = batch.size

        # Convert to Numo arrays (simplified - assumes fixed length for demo)
        max_src_len = batch.map { |s| s[:src_ids].length }.max
        max_tgt_len = batch.map { |s| s[:tgt_ids].length }.max

        src_batch = Numo::Int32.zeros(batch_size, max_src_len)
        tgt_batch = Numo::Int32.zeros(batch_size, max_tgt_len)
        targets = Numo::Int32.zeros(batch_size)

        batch.each_with_index do |sample, i|
          src_batch[i, 0...sample[:src_ids].length] = Numo::Int32.cast(sample[:src_ids])
          tgt_batch[i, 0...sample[:tgt_ids].length] = Numo::Int32.cast(sample[:tgt_ids])
          targets[i] = sample[:target]
        end

        # Forward pass through Transformer
        logits = @model.forward(src_batch, tgt_batch)

        # Get predictions for the last token position
        predictions = Numo::DFloat.zeros(batch_size, logits.shape[2])
        batch_size.times do |i|
          last_pos = batch[i][:tgt_ids].length - 1
          predictions[i, true] = logits[i, last_pos, true]
        end

        # Apply softmax to get probabilities
        predictions = ML::NNUtils.softmax(predictions, axis: 1)
      else
        # Simple format: single input array
        inputs = batch.map { |sample| sample[:input] }
        targets = batch.map { |sample| sample[:target] }
        predictions = @model.forward(inputs)
      end

      # Compute loss
      loss = @loss_function.compute(predictions, targets)

      # Backward pass (simplified - gradient computation not implemented)
      # In a full implementation, this would do backpropagation
      gradients = compute_gradients(predictions, targets)

      # Update parameters (simplified - parameter updates not fully implemented)
      # @optimizer.update(@model.parameters, gradients)

      loss
    end

    # Evaluate on validation data
    # @param val_data [Array<Hash>] Validation data
    # @param batch_size [Integer] Batch size
    # @return [Float] Average validation loss
    def evaluate(val_data, batch_size: 32)
      total_loss = 0.0
      num_batches = 0

      val_data.each_slice(batch_size) do |batch|
        # Check if batch has Transformer-specific format
        if batch.first.key?(:src_ids) && batch.first.key?(:tgt_ids)
          # Transformer format
          batch_size_actual = batch.size
          max_src_len = batch.map { |s| s[:src_ids].length }.max
          max_tgt_len = batch.map { |s| s[:tgt_ids].length }.max

          src_batch = Numo::Int32.zeros(batch_size_actual, max_src_len)
          tgt_batch = Numo::Int32.zeros(batch_size_actual, max_tgt_len)
          targets = Numo::Int32.zeros(batch_size_actual)

          batch.each_with_index do |sample, i|
            src_batch[i, 0...sample[:src_ids].length] = Numo::Int32.cast(sample[:src_ids])
            tgt_batch[i, 0...sample[:tgt_ids].length] = Numo::Int32.cast(sample[:tgt_ids])
            targets[i] = sample[:target]
          end

          logits = @model.forward(src_batch, tgt_batch)

          predictions = Numo::DFloat.zeros(batch_size_actual, logits.shape[2])
          batch_size_actual.times do |i|
            last_pos = batch[i][:tgt_ids].length - 1
            predictions[i, true] = logits[i, last_pos, true]
          end

          predictions = ML::NNUtils.softmax(predictions, axis: 1)
        else
          # Simple format
          inputs = batch.map { |sample| sample[:input] }
          targets = batch.map { |sample| sample[:target] }
          predictions = @model.forward(inputs)
        end

        # Compute loss
        loss = @loss_function.compute(predictions, targets)
        total_loss += loss
        num_batches += 1
      end

      avg_loss = num_batches > 0 ? total_loss / num_batches : 0.0
      @history['val_loss'] << avg_loss

      avg_loss
    end

    # Train for multiple epochs
    # @param train_data [Array<Hash>] Training data
    # @param val_data [Array<Hash>, nil] Validation data (optional)
    # @param epochs [Integer] Number of epochs
    # @param batch_size [Integer] Batch size
    # @param verbose [Boolean] Whether to print progress
    # @return [Hash] Training history
    def fit(train_data, val_data: nil, epochs: 10, batch_size: 32, verbose: true)
      epochs.times do |epoch|
        # Train
        train_loss = train_epoch(train_data, batch_size: batch_size)

        # Validate
        val_loss = val_data ? evaluate(val_data, batch_size: batch_size) : nil

        # Print progress
        if verbose
          msg = "Epoch #{epoch + 1}/#{epochs} - Loss: #{train_loss.round(4)}"
          msg += " - Val Loss: #{val_loss.round(4)}" if val_loss
          puts msg
        end

        # Early stopping or learning rate scheduling could be added here
      end

      @history
    end

    # Save training state
    # @param filepath [String] Path to save file
    def save_checkpoint(filepath)
      checkpoint = {
        epoch: @current_epoch,
        history: @history,
        optimizer_state: @optimizer.instance_variables.each_with_object({}) do |var, hash|
          hash[var] = @optimizer.instance_variable_get(var)
        end
      }

      File.open(filepath, 'w') do |f|
        f.write(checkpoint.to_json)
      end
    end

    # Load training state
    # @param filepath [String] Path to checkpoint file
    def load_checkpoint(filepath)
      return unless File.exist?(filepath)

      checkpoint = JSON.parse(File.read(filepath), symbolize_names: true)
      @current_epoch = checkpoint[:epoch]
      @history = checkpoint[:history]

      # Restore optimizer state
      checkpoint[:optimizer_state]&.each do |var, value|
        @optimizer.instance_variable_set(var, value)
      end
    end

    private

    # Compute gradients (simplified interface)
    # @param predictions [Numo::DFloat] Model predictions
    # @param targets [Numo::Int32] Target values
    # @return [Hash] Gradients for each parameter
    def compute_gradients(predictions, targets)
      # This is a simplified gradient computation
      # In a real implementation, this would involve backpropagation
      # through the entire model

      # For demonstration, compute gradient of loss w.r.t. predictions
      output_grad = @loss_function.gradient(predictions, targets)

      # Return gradient dictionary
      # In practice, this would contain gradients for all model parameters
      {
        'output' => output_grad
      }
    end
  end

  # Learning rate schedulers
  module LRSchedulers
    # Step learning rate decay
    class StepLR
      # @param optimizer [Optimizers::SGD, Optimizers::Adam] Optimizer
      # @param step_size [Integer] Period of learning rate decay
      # @param gamma [Float] Multiplicative factor of learning rate decay
      def initialize(optimizer, step_size: 10, gamma: 0.1)
        @optimizer = optimizer
        @step_size = step_size
        @gamma = gamma
        @initial_lr = optimizer.learning_rate
        @current_step = 0
      end

      # Step the scheduler
      def step
        @current_step += 1
        if @current_step % @step_size == 0
          new_lr = @optimizer.learning_rate * @gamma
          @optimizer.instance_variable_set(:@learning_rate, new_lr)
        end
      end

      # Reset scheduler
      def reset
        @current_step = 0
        @optimizer.instance_variable_set(:@learning_rate, @initial_lr)
      end
    end

    # Exponential learning rate decay
    class ExponentialLR
      # @param optimizer [Optimizers::SGD, Optimizers::Adam] Optimizer
      # @param gamma [Float] Multiplicative factor of learning rate decay
      def initialize(optimizer, gamma: 0.95)
        @optimizer = optimizer
        @gamma = gamma
        @initial_lr = optimizer.learning_rate
      end

      # Step the scheduler
      def step
        new_lr = @optimizer.learning_rate * @gamma
        @optimizer.instance_variable_set(:@learning_rate, new_lr)
      end

      # Reset scheduler
      def reset
        @optimizer.instance_variable_set(:@learning_rate, @initial_lr)
      end
    end
  end
end
