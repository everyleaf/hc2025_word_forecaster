class Prediction < ApplicationRecord
  # Associations
  belongs_to :training_model

  # Validations
  validates :input_text, presence: true
  validates :decoder_type, presence: true, inclusion: {
    in: %w[greedy temperature topk topp beam],
    message: "%{value} is not a valid decoder type"
  }
  validates :temperature, numericality: { greater_than: 0 }, allow_nil: true
  validates :top_k, numericality: { only_integer: true, greater_than: 0 }, allow_nil: true
  validates :top_p, numericality: { greater_than: 0, less_than_or_equal_to: 1 }, allow_nil: true
  validates :beam_width, numericality: { only_integer: true, greater_than: 0 }, allow_nil: true
  validates :max_tokens, numericality: { only_integer: true, greater_than: 0 }, allow_nil: true
  validates :tokens_generated, numericality: { only_integer: true, greater_than_or_equal_to: 0 }, allow_nil: true

  # Scopes
  scope :recent, -> { order(created_at: :desc) }
  scope :by_decoder_type, ->(type) { where(decoder_type: type) }
  scope :for_model, ->(model_id) { where(training_model_id: model_id) }

  # Decoder type methods
  def greedy?
    decoder_type == 'greedy'
  end

  def temperature?
    decoder_type == 'temperature'
  end

  def topk?
    decoder_type == 'topk'
  end

  def topp?
    decoder_type == 'topp'
  end

  def beam?
    decoder_type == 'beam'
  end

  # Get decoder parameters as hash
  def decoder_params
    case decoder_type
    when 'temperature'
      { temperature: temperature }
    when 'topk'
      { k: top_k, temperature: temperature }
    when 'topp'
      { p: top_p, temperature: temperature }
    when 'beam'
      { beam_width: beam_width }
    else
      {}
    end
  end
end
