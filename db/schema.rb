# This file is auto-generated from the current state of the database. Instead
# of editing this file, please use the migrations feature of Active Record to
# incrementally modify your database, and then regenerate this schema definition.
#
# This file is the source Rails uses to define your schema when running `bin/rails
# db:schema:load`. When creating a new database, `bin/rails db:schema:load` tends to
# be faster and is potentially less error prone than running all of your
# migrations from scratch. Old migrations may fail to apply correctly if those
# migrations use external dependencies or application code.
#
# It's strongly recommended that you check this file into your version control system.

ActiveRecord::Schema[8.0].define(version: 2025_10_10_052034) do
  create_table "predictions", force: :cascade do |t|
    t.integer "training_model_id", null: false
    t.text "input_text", null: false
    t.text "generated_text"
    t.string "decoder_type", null: false
    t.float "temperature"
    t.integer "top_k"
    t.float "top_p"
    t.integer "beam_width"
    t.integer "max_tokens"
    t.integer "tokens_generated"
    t.datetime "created_at", null: false
    t.datetime "updated_at", null: false
    t.json "input_tokens"
    t.json "candidate_tokens"
    t.index ["created_at"], name: "index_predictions_on_created_at"
    t.index ["decoder_type"], name: "index_predictions_on_decoder_type"
    t.index ["training_model_id"], name: "index_predictions_on_training_model_id"
  end

  create_table "texts", force: :cascade do |t|
    t.text "content"
    t.string "source"
    t.datetime "created_at", null: false
    t.datetime "updated_at", null: false
  end

  create_table "training_models", force: :cascade do |t|
    t.string "name", null: false
    t.integer "vocab_size"
    t.integer "d_model"
    t.integer "num_heads"
    t.integer "num_encoder_layers"
    t.integer "num_decoder_layers"
    t.integer "d_ff"
    t.integer "max_len"
    t.float "dropout_rate"
    t.string "model_path"
    t.string "vocab_path"
    t.string "status", default: "untrained", null: false
    t.float "training_loss"
    t.float "validation_loss"
    t.integer "epochs_trained", default: 0
    t.datetime "created_at", null: false
    t.datetime "updated_at", null: false
    t.text "error_message"
    t.index ["name"], name: "index_training_models_on_name"
    t.index ["status"], name: "index_training_models_on_status"
  end

  add_foreign_key "predictions", "training_models"
end
