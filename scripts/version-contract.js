#!/usr/bin/env node
/**
 * One release-version contract for lloyal.node. `package.json.version` names the
 * wrapper package; `nativeVersion` names the native platform packages and the
 * backend-pack channel. Native producers and runtime consumers read the same
 * field, and the release plan validates the mode before any build job starts.
 */
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const semver = require('semver');
const { nativeVersionOf } = require('../native-version');

const ROOT = path.join(__dirname, '..');
const PKG_PATH = path.join(ROOT, 'package.json');

function readPackage() {
  return JSON.parse(fs.readFileSync(PKG_PATH, 'utf8'));
}

function validate(pkg, mode) {
  const version = pkg.version;
  const nativeVersion = nativeVersionOf(pkg);
  const deps = Object.entries(pkg.optionalDependencies || {});
  for (const [label, value] of [['version', version], ['nativeVersion', nativeVersion]]) {
    if (!value || !semver.valid(value)) throw new Error(`package.json ${label} is missing or invalid`);
  }
  if (deps.length === 0) throw new Error('package.json needs optionalDependencies for platform packages');
  if (deps.some(([, pin]) => pin !== nativeVersion)) {
    throw new Error(`every optionalDependency must pin nativeVersion ${nativeVersion}`);
  }
  if (mode === 'metadata') {
    if (version === nativeVersion) throw new Error('metadata release needs a wrapper version distinct from nativeVersion');
  } else if (mode === 'native') {
    if (version !== nativeVersion) throw new Error('native release requires package version and nativeVersion to match');
  } else {
    throw new Error(`unknown release mode ${mode}`);
  }
  return { version, nativeVersion, deps };
}

function checkRegistry(deps, nativeVersion) {
  for (const [name] of deps) {
    execFileSync('npm', ['view', `${name}@${nativeVersion}`, 'version'], { stdio: 'ignore' });
  }
}

if (require.main === module) {
  const mode = process.argv[2];
  const pkg = readPackage();
  const { version, nativeVersion, deps } = validate(pkg, mode);
  if (process.argv.includes('--check-registry')) checkRegistry(deps, nativeVersion);
  console.log(`[version-contract] ${mode} release: wrapper ${version}, native ${nativeVersion}`);
}

module.exports = { readPackage, validate, checkRegistry, nativeVersionOf };
