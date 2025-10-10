class TrainingModel < ApplicationRecord
  # Associations
  has_many :predictions, dependent: :destroy

  # Validations
  validates :name, presence: true, uniqueness: true
  validates :status, presence: true, inclusion: { in: %w[untrained training trained failed] }
  validates :vocab_size, numericality: { only_integer: true, greater_than: 0 }, allow_nil: true
  validates :d_model, numericality: { only_integer: true, greater_than: 0 }, allow_nil: true
  validates :num_heads, numericality: { only_integer: true, greater_than: 0 }, allow_nil: true
  validates :num_encoder_layers, numericality: { only_integer: true, greater_than: 0 }, allow_nil: true
  validates :num_decoder_layers, numericality: { only_integer: true, greater_than: 0 }, allow_nil: true
  validates :d_ff, numericality: { only_integer: true, greater_than: 0 }, allow_nil: true
  validates :max_len, numericality: { only_integer: true, greater_than: 0 }, allow_nil: true
  validates :dropout_rate, numericality: { greater_than_or_equal_to: 0, less_than_or_equal_to: 1 }, allow_nil: true
  validates :epochs_trained, numericality: { only_integer: true, greater_than_or_equal_to: 0 }

  # Scopes
  scope :trained, -> { where(status: 'trained') }
  scope :untrained, -> { where(status: 'untrained') }
  scope :training, -> { where(status: 'training') }
  scope :recent, -> { order(created_at: :desc) }

  # Status methods
  def untrained?
    status == 'untrained'
  end

  def training?
    status == 'training'
  end

  def trained?
    status == 'trained'
  end

  def failed?
    status == 'failed'
  end

  def mark_as_training!
    update!(status: 'training')
  end

  def mark_as_trained!
    update!(status: 'trained')
  end

  def mark_as_failed!(error_message = nil)
    update!(status: 'failed', error_message: error_message)
  end

  # Get model configuration hash
  def config
    {
      vocab_size: vocab_size,
      d_model: d_model,
      num_heads: num_heads,
      num_encoder_layers: num_encoder_layers,
      num_decoder_layers: num_decoder_layers,
      d_ff: d_ff,
      max_len: max_len,
      dropout_rate: dropout_rate
    }.compact
  end
end
