FactoryBot.define do
  factory :prediction do
    training_model { nil }
    input_text { "MyText" }
    generated_text { "MyText" }
    decoder_type { "MyString" }
    temperature { 1.5 }
    top_k { 1 }
    top_p { 1.5 }
    beam_width { 1 }
    max_tokens { 1 }
    tokens_generated { 1 }
  end
end
