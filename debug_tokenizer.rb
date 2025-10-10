require_relative 'lib/tokenizer'
require 'numo/narray'

ENV['MECAB_PATH'] ||= '/opt/homebrew/lib/libmecab.dylib'

tokenizer = Tokenizer.new

sample_texts = [
  "今日は良い天気です",
  "明日も晴れるでしょう",
  "東京は日本の首都です"
]

tokenizer.build_vocab(sample_texts)

puts "語彙サイズ: #{tokenizer.vocab_size}"
puts "word2id: #{tokenizer.word2id.inspect}"

input_text = "今日は"
puts "\n入力: #{input_text}"

tokens = tokenizer.tokenize(input_text)
puts "トークン: #{tokens.inspect}"

input_ids = tokenizer.text_to_ids(input_text, add_special_tokens: true)
puts "input_ids: #{input_ids.inspect}"
puts "input_ids class: #{input_ids.class}"
puts "input_ids empty?: #{input_ids.empty?}"

begin
  src_ids = Numo::Int32.cast(input_ids)
  puts "src_ids shape before reshape: #{src_ids.shape.inspect}"
  puts "src_ids size: #{src_ids.size}"

  # Try explicit reshape
  src_ids_explicit = src_ids.reshape(1, 4)
  puts "Explicit reshape(1, 4) shape: #{src_ids_explicit.shape.inspect}"

  # Try with negative index
  src_ids_neg = src_ids.reshape(1, src_ids.size)
  puts "reshape(1, size) shape: #{src_ids_neg.shape.inspect}"

  puts "Success!"
rescue => e
  puts "Error: #{e.message}"
  puts e.backtrace.first(5)
end
