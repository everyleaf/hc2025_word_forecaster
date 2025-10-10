class PredictionsController < ApplicationController
  before_action :set_training_model, only: [:index, :new, :create]
  before_action :set_prediction, only: [:show]

  def index
    @predictions = @training_model.predictions.recent.page(params[:page]).per(20)
  end

  def new
    unless @training_model.trained?
      redirect_to @training_model, alert: 'このモデルはまだ学習されていません。'
      return
    end

    @prediction = @training_model.predictions.build(
      decoder_type: 'greedy',
      temperature: 1.0,
      top_k: 50,
      top_p: 0.9,
      beam_width: 5,
      max_tokens: 50
    )
  end

  def create
    unless @training_model.trained?
      redirect_to @training_model, alert: 'このモデルはまだ学習されていません。'
      return
    end

    @prediction = @training_model.predictions.build(prediction_params)

    # TODO: Implement actual prediction logic using ML::Inference
    # For now, just save the prediction without generating text
    @prediction.generated_text = "[予測結果はまだ実装されていません]"
    @prediction.tokens_generated = 0

    if @prediction.save
      redirect_to @prediction, notice: '予測が完了しました。'
    else
      render :new, status: :unprocessable_entity
    end
  end

  def show
  end

  private

  def set_training_model
    @training_model = TrainingModel.find(params[:training_model_id])
  end

  def set_prediction
    @prediction = Prediction.find(params[:id])
  end

  def prediction_params
    params.require(:prediction).permit(
      :input_text,
      :decoder_type,
      :temperature,
      :top_k,
      :top_p,
      :beam_width,
      :max_tokens
    )
  end
end
