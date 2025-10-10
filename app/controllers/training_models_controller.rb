class TrainingModelsController < ApplicationController
  before_action :set_training_model, only: [:show, :destroy, :train]

  def index
    @training_models = TrainingModel.recent.page(params[:page]).per(20)
  end

  def new
    @training_model = TrainingModel.new(
      # Default configuration (軽量設定 - N-gramモデル用)
      # 注: num_headsはN-gramの次数として使用されます（2=bigram, 3=trigram）
      d_model: 64,              # N-gramでは未使用（最小値）
      num_heads: 3,             # N-gram次数（3=trigram推奨）
      num_encoder_layers: 1,    # N-gramでは未使用（最小値）
      num_decoder_layers: 1,    # N-gramでは未使用（最小値）
      d_ff: 128,                # N-gramでは未使用（最小値）
      max_len: 100,             # N-gramでは未使用（最小値）
      dropout_rate: 0.0         # N-gramでは未使用
    )
  end

  def create
    @training_model = TrainingModel.new(training_model_params)

    if @training_model.save
      redirect_to @training_model, notice: 'モデルが作成されました。'
    else
      render :new, status: :unprocessable_entity
    end
  end

  def show
    @predictions = @training_model.predictions.recent.limit(10)
  end

  def destroy
    @training_model.destroy
    redirect_to training_models_url, notice: 'モデルが削除されました。'
  end

  def train
    if @training_model.training?
      redirect_to @training_model, alert: 'このモデルは既に学習中です。'
      return
    end

    if @training_model.trained?
      redirect_to @training_model, alert: 'このモデルは既に学習済みです。'
      return
    end

    # Clear previous error message when retrying
    @training_model.update(error_message: nil) if @training_model.failed?

    # Start background training job
    ModelTrainingJob.perform_later(
      @training_model.id,
      epochs: params[:epochs]&.to_i || 10,
      batch_size: params[:batch_size]&.to_i || 32,
      learning_rate: params[:learning_rate]&.to_f || 0.001
    )

    redirect_to @training_model, notice: 'モデルの学習を開始しました。バックグラウンドで実行されます。'
  end

  private

  def set_training_model
    @training_model = TrainingModel.find(params[:id])
  end

  def training_model_params
    params.require(:training_model).permit(
      :name,
      :d_model,
      :num_heads,
      :num_encoder_layers,
      :num_decoder_layers,
      :d_ff,
      :max_len,
      :dropout_rate
    )
  end
end
