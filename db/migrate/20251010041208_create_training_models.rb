class CreateTrainingModels < ActiveRecord::Migration[8.0]
  def change
    create_table :training_models do |t|
      t.string :name
      t.integer :vocab_size
      t.integer :d_model
      t.integer :num_heads
      t.integer :num_encoder_layers
      t.integer :num_decoder_layers
      t.integer :d_ff
      t.integer :max_len
      t.float :dropout_rate
      t.string :model_path
      t.string :vocab_path
      t.string :status
      t.float :training_loss
      t.float :validation_loss
      t.integer :epochs_trained

      t.timestamps
    end
  end
end
