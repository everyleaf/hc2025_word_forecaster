class Text < ApplicationRecord
  # Validations
  validates :content, presence: true
  validates :source, length: { maximum: 255 }

  # Scopes
  scope :recent, -> { order(created_at: :desc) }
  scope :by_source, ->(source) { where(source: source) }
end
