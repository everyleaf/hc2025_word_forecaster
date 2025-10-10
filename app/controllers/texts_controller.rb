class TextsController < ApplicationController
  before_action :set_text, only: [:show, :destroy]

  def index
    @texts = Text.recent.page(params[:page]).per(20)
  end

  def new
    @text = Text.new
  end

  def create
    uploaded_file = params[:text][:file]

    if uploaded_file.blank?
      @text = Text.new
      @text.errors.add(:base, 'ファイルを選択してください')
      render :new, status: :unprocessable_entity
      return
    end

    # ファイルの拡張子チェック
    unless uploaded_file.content_type == 'text/plain' || uploaded_file.original_filename.end_with?('.txt')
      @text = Text.new
      @text.errors.add(:base, '.txt形式のファイルのみアップロード可能です')
      render :new, status: :unprocessable_entity
      return
    end

    # ファイル内容を読み込み
    file_content = uploaded_file.read.force_encoding('UTF-8')

    @text = Text.new(
      content: file_content,
      source: uploaded_file.original_filename
    )

    if @text.save
      redirect_to @text, notice: "テキストファイル「#{uploaded_file.original_filename}」が正常にアップロードされました。"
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
