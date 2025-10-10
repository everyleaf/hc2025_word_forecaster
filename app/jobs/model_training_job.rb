class ModelTrainingJob < ApplicationJob
  queue_as :default

  def perform(training_model_id, epochs: 10, batch_size: 32, learning_rate: 0.001)
    training_model = TrainingModel.find(training_model_id)

    begin
      # Mark as training
      training_model.mark_as_training!

      # Load required libraries
      require_relative '../../lib/tokenizer'
      require_relative '../../lib/ml/transformer'
      require_relative '../../lib/ml/training'

      # Set MECAB_PATH
      ENV['MECAB_PATH'] ||= '/opt/homebrew/lib/libmecab.dylib'
      require 'natto'

      # 1. Prepare training data
      texts = Text.pluck(:content)

      if texts.empty?
        training_model.mark_as_failed!('学習用テキストが登録されていません。テキストをアップロードしてから学習を開始してください。')
        return
      end

      # 2. Build vocabulary with Tokenizer
      tokenizer = Tokenizer.new
      tokenizer.build_vocab(texts, min_freq: 2)

      vocab_size = tokenizer.vocab_size
      Rails.logger.info "Vocabulary size: #{vocab_size}"

      # 3. Create Transformer model with configuration
      config = training_model.config.merge(vocab_size: vocab_size)

      model = ML::Transformer.new(
        vocab_size: config[:vocab_size],
        d_model: config[:d_model] || 512,
        num_heads: config[:num_heads] || 8,
        num_encoder_layers: config[:num_encoder_layers] || 6,
        num_decoder_layers: config[:num_decoder_layers] || 6,
        d_ff: config[:d_ff] || 2048,
        max_len: config[:max_len] || 5000,
        dropout_rate: config[:dropout_rate] || 0.1
      )

      # 4. Prepare training data (simplified - for demonstration)
      # In production, you'd want proper sequence-to-sequence pairs
      train_data = prepare_training_data(texts, tokenizer)

      if train_data.empty?
        training_model.mark_as_failed!('学習データの準備に失敗しました。テキストが短すぎる可能性があります。')
        return
      end

      # 5. Create optimizer and trainer
      optimizer = ML::Optimizers::Adam.new(learning_rate: learning_rate)
      trainer = ML::Trainer.new(
        model: model,
        optimizer: optimizer,
        loss_function: ML::LossFunctions::CrossEntropyLoss
      )

      # 6. Train the model
      history = trainer.fit(
        train_data,
        epochs: epochs,
        batch_size: batch_size,
        verbose: true
      )

      # 7. Save model and vocabulary
      model_dir = Rails.root.join('storage', 'models', training_model.id.to_s)
      FileUtils.mkdir_p(model_dir)

      model_path = model_dir.join('model.json')
      vocab_path = model_dir.join('vocab.txt')

      # Save vocabulary
      tokenizer.save_vocab(vocab_path.to_s)

      # Save model configuration (parameters would need custom serialization)
      model_config = {
        config: model.config,
        summary: model.summary
      }
      File.write(model_path, JSON.pretty_generate(model_config))

      # 8. Update training model record
      final_train_loss = history['train_loss'].last
      final_val_loss = history['val_loss'].last

      training_model.update!(
        status: 'trained',
        vocab_size: vocab_size,
        model_path: model_path.to_s,
        vocab_path: vocab_path.to_s,
        training_loss: final_train_loss,
        validation_loss: final_val_loss,
        epochs_trained: epochs
      )

      Rails.logger.info "Training completed for model #{training_model.name}"

    rescue StandardError => e
      Rails.logger.error "Training failed: #{e.message}"
      Rails.logger.error e.backtrace.join("\n")

      # Save error message to database
      error_msg = "#{e.class.name}: #{e.message}\n\n最初の5行のスタックトレース:\n#{e.backtrace.first(5).join("\n")}"
      training_model.mark_as_failed!(error_msg)

      raise
    end
  end

  private

  def prepare_training_data(texts, tokenizer)
    training_data = []

    texts.each do |text|
      # Tokenize
      tokens = tokenizer.tokenize(text)
      next if tokens.length < 3 # Need at least 3 tokens for src, tgt, target

      # Create input-output pairs
      # For Transformer: src_ids (context) -> tgt_ids (shifted sequence) -> target (next token)
      (1...[tokens.length - 1, 10].min).each do |i|
        src_tokens = tokens[0..i-1]      # Context tokens
        tgt_tokens = tokens[0..i]        # Shifted tokens (for decoder input)
        target_token = tokens[i + 1]     # Next token to predict

        # Encode tokens
        src_ids = tokenizer.encode(src_tokens, add_special_tokens: true)
        tgt_ids = tokenizer.encode(tgt_tokens, add_special_tokens: true)
        target_id = tokenizer.token_to_id(target_token)

        # Skip if encoding failed
        next if src_ids.empty? || tgt_ids.empty? || target_id.nil?

        # Create training example
        # Format: src_ids for encoder, tgt_ids for decoder, target for loss
        training_data << {
          src_ids: src_ids,
          tgt_ids: tgt_ids,
          target: target_id
        }

        break if training_data.length >= 1000 # Limit for demo
      end

      break if training_data.length >= 1000
    end

    training_data
  end
end
