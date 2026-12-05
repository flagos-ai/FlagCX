# frozen_string_literal: true
require "json"

module HardwarePolicy
  POLICY = JSON.parse(File.read(File.expand_path("../../configs/hardware_workloads.json", __dir__))).freeze
  LEGACY = %w[unittest perf perf-test-experimental torch-api coverage].freeze
  def self.allowed?(platform, workload)
    POLICY.fetch(platform, LEGACY).include?(workload)
  end
end
