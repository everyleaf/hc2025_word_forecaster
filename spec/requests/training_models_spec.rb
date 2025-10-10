require 'rails_helper'

RSpec.describe "TrainingModels", type: :request do
  describe "GET /index" do
    it "returns http success" do
      get "/training_models/index"
      expect(response).to have_http_status(:success)
    end
  end

  describe "GET /new" do
    it "returns http success" do
      get "/training_models/new"
      expect(response).to have_http_status(:success)
    end
  end

  describe "GET /create" do
    it "returns http success" do
      get "/training_models/create"
      expect(response).to have_http_status(:success)
    end
  end

  describe "GET /show" do
    it "returns http success" do
      get "/training_models/show"
      expect(response).to have_http_status(:success)
    end
  end

  describe "GET /destroy" do
    it "returns http success" do
      get "/training_models/destroy"
      expect(response).to have_http_status(:success)
    end
  end

end
