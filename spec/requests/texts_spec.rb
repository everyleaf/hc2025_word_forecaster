require 'rails_helper'

RSpec.describe "Texts", type: :request do
  describe "GET /index" do
    it "returns http success" do
      get "/texts/index"
      expect(response).to have_http_status(:success)
    end
  end

  describe "GET /new" do
    it "returns http success" do
      get "/texts/new"
      expect(response).to have_http_status(:success)
    end
  end

  describe "GET /create" do
    it "returns http success" do
      get "/texts/create"
      expect(response).to have_http_status(:success)
    end
  end

  describe "GET /show" do
    it "returns http success" do
      get "/texts/show"
      expect(response).to have_http_status(:success)
    end
  end

  describe "GET /destroy" do
    it "returns http success" do
      get "/texts/destroy"
      expect(response).to have_http_status(:success)
    end
  end

end
