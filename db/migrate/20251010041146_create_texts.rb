class CreateTexts < ActiveRecord::Migration[8.0]
  def change
    create_table :texts do |t|
      t.text :content
      t.string :source

      t.timestamps
    end
  end
end
