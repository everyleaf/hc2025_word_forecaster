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
      input_text: params[:input_text],
      decoder_type: params[:decoder_type] || 'greedy',
      temperature: params[:temperature]&.to_f || 1.0,
      top_k: params[:top_k]&.to_i || 50,
      top_p: params[:top_p]&.to_f || 0.9,
      beam_width: params[:beam_width]&.to_i || 5,
      max_tokens: params[:max_tokens]&.to_i || 50
    )
  end

  def create
    unless @training_model.trained?
      redirect_to @training_model, alert: 'このモデルはまだ学習されていません。'
      return
    end

    @prediction = @training_model.predictions.build(prediction_params)

    begin
      # Execute prediction using PredictionService
      service = PredictionService.new(@training_model)

      result = service.predict(
        @prediction.input_text,
        decoder_type: @prediction.decoder_type,
        temperature: @prediction.temperature,
        top_k: @prediction.top_k,
        top_p: @prediction.top_p,
        beam_width: @prediction.beam_width,
        max_tokens: @prediction.max_tokens
      )

      # Update prediction with results
      @prediction.generated_text = result[:generated_text]
      @prediction.input_tokens = result[:input_tokens]
      @prediction.candidate_tokens = result[:candidate_tokens]
      @prediction.tokens_generated = result[:tokens_generated]

      if @prediction.save
        redirect_to @prediction, notice: '予測が完了しました。'
      else
        render :new, status: :unprocessable_entity
      end

    rescue StandardError => e
      Rails.logger.error "Prediction failed: #{e.message}"
      Rails.logger.error e.backtrace.join("\n")

      @prediction.errors.add(:base, "予測の実行中にエラーが発生しました: #{e.message}")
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
