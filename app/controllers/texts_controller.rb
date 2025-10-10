class TextsController < ApplicationController
  before_action :set_text, only: [:show, :destroy]

  def index
    @texts = Text.recent.page(params[:page]).per(20)
  end

  def new
    @text = Text.new
  end

  def create
    @text = Text.new(text_params)

    if @text.save
      redirect_to @text, notice: 'テキストが正常にアップロードされました。'
    else
      render :new, status: :unprocessable_entity
    end
  end

  def show
  end

  def destroy
    @text.destroy
    redirect_to texts_url, notice: 'テキストが削除されました。'
  end

  private

  def set_text
    @text = Text.find(params[:id])
  end

  def text_params
    params.require(:text).permit(:content, :source)
  end
end
