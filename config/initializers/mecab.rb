# MeCab configuration for natto gem
# Set the path to the MeCab library before requiring natto
ENV['MECAB_PATH'] ||= '/opt/homebrew/lib/libmecab.dylib'

# Require natto after setting MECAB_PATH
require 'natto'
