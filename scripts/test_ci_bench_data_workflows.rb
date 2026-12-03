require 'fileutils'
require 'json'
require 'tmpdir'
require 'yaml'

def jobs(workflow)
  path = File.expand_path("../.github/workflows/#{workflow}.yml", __dir__)
  YAML.safe_load(File.read(path)).fetch('jobs')
end

def require_step(job, name)
  job.fetch('steps').find { |step| step['name'] == name } || abort("Missing step: #{name}")
end

# A failed red plan must fail the check and must stop before requesting data.
red = jobs('sentinel-red-green').fetch('red')
abort('The red check must run independently') if red['needs'] || red['if']
plan = require_step(red, 'Plan red verification')
abort('The planning pipeline must use Bash with pipefail') unless plan['shell'] == 'bash'
Dir.mktmpdir do |dir|
  Dir.chdir(dir) do
    FileUtils.mkdir_p('scripts')
    env = { 'GITHUB_OUTPUT' => File.join(dir, 'output') }
    File.write('scripts/sentinel_red_green.py', 'raise SystemExit(2)')
    abort('Planning failure was ignored') if system(env, 'bash', '-e', '-o', 'pipefail', '-c', plan.fetch('run'))
    abort('Failed plan produced an output') if File.exist?(env.fetch('GITHUB_OUTPUT'))
    [0, 1].each do |count|
      File.write('scripts/sentinel_red_green.py', "print('SENTINEL_PLAN_COUNT=#{count}')")
      system(env, 'bash', '-e', '-o', 'pipefail', '-c', plan.fetch('run')) || abort('Valid plan failed')
      abort('Incorrect planning output') unless File.read(env.fetch('GITHUB_OUTPUT')) == "has_targets=#{count}\n"
      File.delete(env.fetch('GITHUB_OUTPUT'))
    end
  end
end

# Single consumers should use the data prepared in their own job.
{ 'ci' => 'test-integration', 'audit' => 'baseline-proof' }.each do |workflow, job|
  consumer = jobs(workflow).fetch(job)
  abort("#{job} must run independently") if consumer['needs'] || consumer['if']
  unless consumer.fetch('steps').any? { |step| step['uses'] == './.github/actions/prepare-bench-data' }
    abort("#{job} must prepare its own data")
  end
end

# The heavy consumer must see the regenerated file while keeping its checkout's baseline.
heavy = jobs('test-heavy')
producer = heavy.fetch('prepare-data')
consumer = heavy.fetch('heavy-shards')
abort('Shards must wait for data preparation') unless consumer['needs'] == 'prepare-data'
pack = require_step(producer, 'Pack prepared benchmark data')
upload = require_step(producer, 'Upload prepared benchmark data').fetch('with')
download = require_step(consumer, 'Download prepared benchmark data').fetch('with')
unpack = require_step(consumer, 'Extract prepared benchmark data')
unless upload.fetch('name') == download.fetch('name') && File.basename(upload.fetch('path')) == download.fetch('name')
  abort('Artifact names differ')
end
abort('Upload must preserve the archive as a file') unless upload['archive'] == false
Dir.mktmpdir do |dir|
  env = { 'RUNNER_TEMP' => dir }
  regenerated = 'data/qp_dense_a/problem.qps'
  baseline = 'data/baseline_objectives/objectives.csv'
  FileUtils.mkdir_p(File.join(dir, 'producer'))
  FileUtils.mkdir_p(File.join(dir, 'consumer'))
  Dir.chdir(File.join(dir, 'producer')) do
    FileUtils.mkdir_p([File.dirname(regenerated), File.dirname(baseline)])
    File.write(regenerated, "regenerated\n")
    File.write(baseline, "stale\n")
    system(env, 'bash', '-e', '-o', 'pipefail', '-c', pack.fetch('run')) || abort('Packing failed')
  end
  Dir.chdir(File.join(dir, 'consumer')) do
    FileUtils.mkdir_p(File.dirname(baseline))
    File.write(baseline, "checked out\n")
    system(env, 'bash', '-e', '-c', unpack.fetch('run')) || abort('Extraction failed')
    abort('Regenerated data was not transferred') unless File.read(regenerated) == "regenerated\n"
    abort('The artifact overwrote the baseline') unless File.read(baseline) == "checked out\n"
  end
end

# The matrix result alone can report success when a shard did not complete.
gate = require_step(heavy.fetch('test-heavy'), 'Require successful preparation and all shards')
partitions = consumer.dig('strategy', 'matrix', 'partition')
outputs = partitions.to_h { |partition| ["shard_#{partition}", 'true'] }
env = {
  'PREPARE_RESULT' => 'success',
  'SHARDS_RESULT' => 'success',
  'SHARD_OUTPUTS' => outputs.to_json
}
command = ['bash', '-e', '-c', gate.fetch('run')]
system(env, *command, out: File::NULL) || abort('The heavy gate rejected all successful shards')
partitions.each do |partition|
  missing = outputs.reject { |name, _| name == "shard_#{partition}" }
  if system(env.merge('SHARD_OUTPUTS' => missing.to_json), *command, out: File::NULL)
    abort("The heavy gate passed without shard #{partition}")
  end
end
puts 'CI benchmark data workflow regressions passed'
