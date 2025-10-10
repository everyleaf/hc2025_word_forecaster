FactoryBot.define do
  factory :training_model do
    name { "MyString" }
    vocab_size { 1 }
    d_model { 1 }
    num_heads { 1 }
    num_encoder_layers { 1 }
    num_decoder_layers { 1 }
    d_ff { 1 }
    max_len { 1 }
    dropout_rate { 1.5 }
    model_path { "MyString" }
    vocab_path { "MyString" }
    status { "MyString" }
    training_loss { 1.5 }
    validation_loss { 1.5 }
    epochs_trained { 1 }
  end
end
