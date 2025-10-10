# frozen_string_literal: true

require 'natto'

# Tokenizer class for Japanese text using MeCab
# Handles tokenization, vocabulary building, and encoding/decoding
class Tokenizer
  attr_reader :vocab, :word2id, :id2word, :mecab

  # Special tokens
  PAD_TOKEN = '<PAD>'
  UNK_TOKEN = '<UNK>'
  BOS_TOKEN = '<BOS>'
  EOS_TOKEN = '<EOS>'

  SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN].freeze

  PAD_ID = 0
  UNK_ID = 1
  BOS_ID = 2
  EOS_ID = 3

  def initialize(vocab: nil)
    @mecab = Natto::MeCab.new
    @vocab = vocab || {}
    @word2id = {}
    @id2word = {}

    # Initialize special tokens
    initialize_special_tokens
  end

  # Tokenize text into words using MeCab
  # @param text [String] Input text
  # @return [Array<String>] Array of tokens
  def tokenize(text)
    tokens = []
    @mecab.parse(text) do |node|
      tokens << node.surface unless node.surface.empty?
    end
    tokens
  end

  # Build vocabulary from texts
  # @param texts [Array<String>] Array of text strings
  # @param min_freq [Integer] Minimum frequency for a word to be included
  # @return [Hash] Vocabulary with word frequencies
  def build_vocab(texts, min_freq: 1)
    # Count word frequencies
    word_freq = Hash.new(0)
    texts.each do |text|
      tokens = tokenize(text)
      tokens.each { |token| word_freq[token] += 1 }
    end

    # Filter by minimum frequency
    filtered_vocab = word_freq.select { |_word, freq| freq >= min_freq }

    # Build word2id and id2word mappings
    @vocab = filtered_vocab
    @word2id = SPECIAL_TOKENS.each_with_index.to_h
    filtered_vocab.keys.each_with_index do |word, idx|
      @word2id[word] = idx + SPECIAL_TOKENS.size
    end

    @id2word = @word2id.invert

    @vocab
  end

  # Encode tokens to IDs
  # @param tokens [Array<String>] Array of tokens
  # @param add_special_tokens [Boolean] Whether to add BOS/EOS tokens
  # @return [Array<Integer>] Array of token IDs
  def encode(tokens, add_special_tokens: false)
    ids = tokens.map { |token| @word2id.fetch(token, UNK_ID) }

    if add_special_tokens
      ids = [BOS_ID] + ids + [EOS_ID]
    end

    ids
  end

  # Decode IDs to tokens
  # @param ids [Array<Integer>] Array of token IDs
  # @param remove_special_tokens [Boolean] Whether to remove special tokens
  # @return [Array<String>] Array of tokens
  def decode(ids, remove_special_tokens: false)
    tokens = ids.map { |id| @id2word.fetch(id, UNK_TOKEN) }

    if remove_special_tokens
      tokens = tokens.reject { |token| SPECIAL_TOKENS.include?(token) }
    end

    tokens
  end

  # Convert text directly to IDs
  # @param text [String] Input text
  # @param add_special_tokens [Boolean] Whether to add BOS/EOS tokens
  # @return [Array<Integer>] Array of token IDs
  def text_to_ids(text, add_special_tokens: false)
    tokens = tokenize(text)
    encode(tokens, add_special_tokens: add_special_tokens)
  end

  # Convert IDs directly to text
  # @param ids [Array<Integer>] Array of token IDs
  # @param remove_special_tokens [Boolean] Whether to remove special tokens
  # @return [String] Decoded text
  def ids_to_text(ids, remove_special_tokens: false)
    tokens = decode(ids, remove_special_tokens: remove_special_tokens)
    tokens.join('')
  end

  # Get vocabulary size
  # @return [Integer] Size of vocabulary
  def vocab_size
    @word2id.size
  end

  # Get token ID
  # @param token [String] Token
  # @return [Integer] Token ID
  def token_to_id(token)
    @word2id.fetch(token, UNK_ID)
  end

  # Get token from ID
  # @param id [Integer] Token ID
  # @return [String] Token
  def id_to_token(id)
    @id2word.fetch(id, UNK_TOKEN)
  end

  # Save vocabulary to file
  # @param filepath [String] Path to save file
  def save_vocab(filepath)
    File.open(filepath, 'w') do |f|
      @word2id.each do |word, id|
        f.puts "#{word}\t#{id}"
      end
    end
  end

  # Load vocabulary from file
  # @param filepath [String] Path to vocab file
  def load_vocab(filepath)
    @word2id = {}
    File.open(filepath, 'r') do |f|
      f.each_line do |line|
        word, id = line.strip.split("\t")
        @word2id[word] = id.to_i
      end
    end
    @id2word = @word2id.invert
  end

  private

  def initialize_special_tokens
    @word2id[PAD_TOKEN] = PAD_ID
    @word2id[UNK_TOKEN] = UNK_ID
    @word2id[BOS_TOKEN] = BOS_ID
    @word2id[EOS_TOKEN] = EOS_ID

    @id2word[PAD_ID] = PAD_TOKEN
    @id2word[UNK_ID] = UNK_TOKEN
    @id2word[BOS_ID] = BOS_TOKEN
    @id2word[EOS_ID] = EOS_TOKEN
  end
end
