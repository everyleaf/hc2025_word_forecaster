class AddErrorMessageToTrainingModels < ActiveRecord::Migration[8.0]
  def change
    add_column :training_models, :error_message, :text
  end
end
