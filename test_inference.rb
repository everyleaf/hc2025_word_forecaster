# frozen_string_literal: true

require_relative 'lib/tokenizer'
require_relative 'lib/ml/transformer'
require_relative 'lib/ml/inference'

puts "=" * 60
puts "推論モジュールのテスト (Inference Module Test)"
puts "=" * 60

# 1. Setup tokenizer and vocabulary
puts "\n1. トークナイザーの初期化..."
tokenizer = Tokenizer.new

# Build simple vocabulary
sample_texts = [
  "今日は良い天気です",
  "明日も晴れるでしょう",
  "東京は日本の首都です"
]

tokenizer.build_vocab(sample_texts)

puts "語彙サイズ: #{tokenizer.vocab_size}"

# 2. Create small Transformer model
puts "\n2. Transformerモデルの作成..."
model = ML::Transformer.new(
  vocab_size: tokenizer.vocab_size,
  d_model: 64,
  num_heads: 4,
  num_encoder_layers: 2,
  num_decoder_layers: 2,
  d_ff: 128,
  max_len: 100,
  dropout_rate: 0.1
)

puts "モデル作成完了"
puts "パラメータ: #{model.summary[:parameters]}"

# 3. Test Greedy Decoder
puts "\n" + "=" * 60
puts "3. Greedy Decoder のテスト"
puts "=" * 60

greedy_decoder = ML::Inference::GreedyDecoder.new(
  model: model,
  tokenizer: tokenizer,
  max_length: 10
)

input_text = "今日は"
puts "入力: #{input_text}"

result = greedy_decoder.generate(input_text, max_new_tokens: 5)
puts "生成結果: #{result[:generated_text]}"
puts "生成トークン数: #{result[:total_tokens]}"
puts "\nトークン詳細:"
result[:tokens].each_with_index do |token_info, i|
  puts "  #{i + 1}. #{token_info[:token]} (確率: #{token_info[:probability].round(4)})"
end

# 4. Test Temperature Decoder
puts "\n" + "=" * 60
puts "4. Temperature Decoder のテスト"
puts "=" * 60

temp_decoder = ML::Inference::TemperatureDecoder.new(
  model: model,
  tokenizer: tokenizer,
  temperature: 0.8,
  max_length: 10
)

puts "入力: #{input_text}"
puts "\nTemperature = 0.8 (デフォルト):"
result = temp_decoder.generate(input_text, max_new_tokens: 5, return_top_k: 3)
puts "生成結果: #{result[:generated_text]}"
puts "\nトークン詳細 (Top-3候補付き):"
result[:tokens].each_with_index do |token_info, i|
  puts "  #{i + 1}. 選択: #{token_info[:token]} (確率: #{token_info[:probability].round(4)})"
  if token_info[:candidates]
    puts "     候補:"
    token_info[:candidates].each do |cand|
      puts "       - #{cand[:token]} (確率: #{cand[:probability].round(4)})"
    end
  end
end

puts "\nTemperature = 1.5 (高温 - よりランダム):"
result = temp_decoder.generate(input_text, max_new_tokens: 5, temperature: 1.5)
puts "生成結果: #{result[:generated_text]}"

puts "\nTemperature = 0.3 (低温 - より決定的):"
result = temp_decoder.generate(input_text, max_new_tokens: 5, temperature: 0.3)
puts "生成結果: #{result[:generated_text]}"

# 5. Test Top-K Decoder
puts "\n" + "=" * 60
puts "5. Top-K Decoder のテスト"
puts "=" * 60

topk_decoder = ML::Inference::TopKDecoder.new(
  model: model,
  tokenizer: tokenizer,
  k: 5,
  temperature: 1.0,
  max_length: 10
)

puts "入力: #{input_text}"
puts "K = 5, Temperature = 1.0"

result = topk_decoder.generate(input_text, max_new_tokens: 5)
puts "生成結果: #{result[:generated_text]}"
puts "生成トークン数: #{result[:total_tokens]}"
puts "\nトークン詳細:"
result[:tokens].each_with_index do |token_info, i|
  puts "  #{i + 1}. #{token_info[:token]} (確率: #{token_info[:probability].round(4)})"
end

# 6. Test Top-P Decoder
puts "\n" + "=" * 60
puts "6. Top-P (Nucleus) Decoder のテスト"
puts "=" * 60

topp_decoder = ML::Inference::TopPDecoder.new(
  model: model,
  tokenizer: tokenizer,
  p: 0.9,
  temperature: 1.0,
  max_length: 10
)

puts "入力: #{input_text}"
puts "P = 0.9, Temperature = 1.0"

result = topp_decoder.generate(input_text, max_new_tokens: 5)
puts "生成結果: #{result[:generated_text]}"
puts "生成トークン数: #{result[:total_tokens]}"
puts "\nトークン詳細:"
result[:tokens].each_with_index do |token_info, i|
  puts "  #{i + 1}. #{token_info[:token]} " \
       "(確率: #{token_info[:nucleus_probability].round(4)}, " \
       "Nucleus size: #{token_info[:nucleus_size]})"
end

# 7. Test Beam Search Decoder
puts "\n" + "=" * 60
puts "7. Beam Search Decoder のテスト"
puts "=" * 60

beam_decoder = ML::Inference::BeamSearchDecoder.new(
  model: model,
  tokenizer: tokenizer,
  beam_width: 3,
  max_length: 10,
  length_penalty: 1.0
)

puts "入力: #{input_text}"
puts "Beam Width = 3, Length Penalty = 1.0"

result = beam_decoder.generate(input_text, max_new_tokens: 5, return_n_best: 3)
puts "\nBest Result:"
puts "  テキスト: #{result[:best_result][:text]}"
puts "  スコア: #{result[:best_result][:score].round(4)}"
puts "  トークン: #{result[:best_result][:tokens].join(', ')}"

puts "\nTop-3 Results:"
result[:all_results].each_with_index do |res, i|
  puts "  #{i + 1}. #{res[:text]} (スコア: #{res[:score].round(4)})"
end

# 8. Compare all decoders
puts "\n" + "=" * 60
puts "8. 全デコーダーの比較"
puts "=" * 60

puts "入力: #{input_text}"
puts "\n結果比較:"

decoders = {
  "Greedy" => greedy_decoder,
  "Temperature(0.8)" => temp_decoder,
  "Top-K(5)" => topk_decoder,
  "Top-P(0.9)" => topp_decoder
}

decoders.each do |name, decoder|
  result = decoder.generate(input_text, max_new_tokens: 5)
  puts "  #{name}: #{result[:generated_text]}"
end

# Beam search
result = beam_decoder.generate(input_text, max_new_tokens: 5)
puts "  Beam Search(3): #{result[:best_result][:text]}"

puts "\n" + "=" * 60
puts "テスト完了！"
puts "=" * 60
