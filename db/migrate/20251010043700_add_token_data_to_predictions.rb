class AddTokenDataToPredictions < ActiveRecord::Migration[8.0]
  def change
    add_column :predictions, :input_tokens, :json
    add_column :predictions, :candidate_tokens, :json
  end
end
