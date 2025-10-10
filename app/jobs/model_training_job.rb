class ModelTrainingJob < ApplicationJob
  queue_as :default

  def perform(training_model_id, epochs: 10, batch_size: 32, learning_rate: 0.001)
    training_model = TrainingModel.find(training_model_id)

    begin
      # Mark as training
      training_model.mark_as_training!

      # Load required libraries
      require_relative '../../lib/tokenizer'
      require_relative '../../lib/ml/ngram_model'

      # Set MECAB_PATH
      ENV['MECAB_PATH'] ||= '/opt/homebrew/lib/libmecab.dylib'
      require 'natto'

      # 1. Prepare training data
      texts = Text.pluck(:content)

      if texts.empty?
        training_model.mark_as_failed!('学習用テキストが登録されていません。テキストをアップロードしてから学習を開始してください。')
        return
      end

      Rails.logger.info "Training N-gram model with #{texts.size} texts"

      # 2. Tokenize texts with MeCab
      tokenizer = Tokenizer.new
      tokenizer.build_vocab(texts, min_freq: 1) # Build vocab to get tokenizer working

      tokenized_texts = texts.map do |text|
        tokenizer.tokenize(text)
      end

      vocab_size = tokenizer.vocab_size
      Rails.logger.info "Vocabulary size: #{vocab_size}"

      # 3. Create and train N-gram model
      # Use n=3 for trigram model (can be adjusted based on training_model config)
      n = training_model.num_heads || 3 # Reuse num_heads field for N value
      model = ML::NgramModel.new(n: n)

      Rails.logger.info "Training #{n}-gram model..."
      model.train(tokenized_texts)

      # Get model statistics
      stats = model.stats
      Rails.logger.info "Model stats: #{stats.inspect}"

      # 4. Save model and vocabulary
      model_dir = Rails.root.join('storage', 'models', training_model.id.to_s)
      FileUtils.mkdir_p(model_dir)

      model_path = model_dir.join('ngram_model.marshal')
      vocab_path = model_dir.join('vocab.txt')

      # Save model
      model.save(model_path.to_s)

      # Save vocabulary
      tokenizer.save_vocab(vocab_path.to_s)

      # 5. Update training model record
      training_model.update!(
        status: 'trained',
        vocab_size: vocab_size,
        model_path: model_path.to_s,
        vocab_path: vocab_path.to_s,
        training_loss: nil, # N-gram models don't have loss in the same way
        validation_loss: nil,
        epochs_trained: 1 # N-gram training is one-pass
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

end
