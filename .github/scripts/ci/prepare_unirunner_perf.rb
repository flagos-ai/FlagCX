#!/usr/bin/env ruby
# frozen_string_literal: true

require "json"
require_relative "hardware_policy"
require "yaml"

selection, topology = ARGV
abort "Usage: #{$PROGRAM_NAME} <platforms-json-or-csv> <intra|simulated-2x4|both>" unless selection && %w[intra simulated-2x4 both].include?(topology)
supported = HardwarePolicy::POLICY.keys.select { |name| HardwarePolicy.allowed?(name, "unirunner-perf") }
requested = if selection.start_with?("[")
              JSON.parse(selection)
            elsif selection == "all"
              supported
            else
              selection.split(",").map(&:strip)
            end
abort "Platforms must be a list of names" unless requested.is_a?(Array) && requested.all? { |p| p.is_a?(String) }
requested = requested.map { |p| p == "musa" ? "mthreads" : p }.uniq
registry = YAML.safe_load(File.read(".github/configs/platforms.yml"))
unknown = requested - registry.fetch("platforms").keys
abort "Unknown platforms: #{unknown.join(', ')}" unless unknown.empty?
exclusions = []
rows = (requested & supported).flat_map do |platform|
  config = YAML.safe_load(File.read(".github/configs/#{platform}.yml"))
  suite = config.fetch("unirunner_perf")
  unless suite.fetch("debug_level", "NONE") == "NONE"
    abort "#{platform}: debug_level must be NONE for performance measurements; use info_diagnostics for separate INFO logs"
  end
  abort "#{platform}: five explicit algorithms required" unless suite.fetch("perf_cases").keys.sort == %w[2 4 6 7 8]
  (topology == "both" ? %w[intra simulated-2x4] : [topology]).map do |mode|
    capabilities = suite.fetch("perf_cases").values.map { |entry| entry.fetch(mode) }
    capabilities.each do |capability|
      abort "#{platform}: invalid capability" unless %w[candidate supported unsupported not_applicable].include?(capability["status"]) && !capability.fetch("reason", "").empty?
    end
    unless capabilities.any? { |capability| %w[candidate supported].include?(capability["status"]) }
      exclusions << "#{platform}/#{mode}: no supported algorithms; #{capabilities.map { |entry| entry.fetch('reason') }.uniq.join('; ')}"
      next
    end
    {
      "platform" => platform, "topology" => mode,
      "runs_on" => JSON.generate(config.fetch("runner_labels")),
      "image" => config.fetch("ci_image"), "set_env" => config.fetch("set_env"),
      "docker_args" => (config.fetch("docker_options") + config.fetch("docker_volumes").map { |v| "--volume=#{v}" }).join("\n"),
      "config" => JSON.generate(suite)
    }
  end.compact
end
outputs = {"matrix" => JSON.generate({"include" => rows}), "has_platforms" => (!rows.empty?).to_s}
puts JSON.pretty_generate(outputs)
if ENV["GITHUB_STEP_SUMMARY"] && !exclusions.empty?
  File.open(ENV.fetch("GITHUB_STEP_SUMMARY"), "a") do |file|
    file.puts "UniRunner performance topology exclusions:\n\n"
    exclusions.each { |reason| file.puts "- #{reason}" }
  end
end
if ENV["GITHUB_OUTPUT"]
  File.open(ENV.fetch("GITHUB_OUTPUT"), "a") { |file| outputs.each { |key, value| file.puts "#{key}=#{value}" } }
end
