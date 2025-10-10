class CreatePredictions < ActiveRecord::Migration[8.0]
  def change
    create_table :predictions do |t|
      t.references :training_model, null: false, foreign_key: true
      t.text :input_text
      t.text :generated_text
      t.string :decoder_type
      t.float :temperature
      t.integer :top_k
      t.float :top_p
      t.integer :beam_width
      t.integer :max_tokens
      t.integer :tokens_generated

      t.timestamps
    end
  end
end
