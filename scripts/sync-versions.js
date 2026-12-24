#!/usr/bin/env node
/**
 * Synchronize all platform package versions with main package version
 *
 * Ensures optionalDependencies in package.json all reference the current version
 * Run before publishing or after `npm version`
 */

const fs = require('fs');
const path = require('path');
const { validate } = require('./version-contract');
const { nativeVersionOf } = require('../native-version');

const ROOT = path.join(__dirname, '..');
const PKG_JSON_PATH = path.join(ROOT, 'package.json');
const wrapperOnly = process.argv.includes('--wrapper-only');

console.log('[sync-versions] Synchronizing package versions...\n');

// Read main package.json
let pkg = JSON.parse(fs.readFileSync(PKG_JSON_PATH, 'utf8'));
const version = pkg.version;
if (!wrapperOnly) pkg.nativeVersion = version;
const nativeVersion = nativeVersionOf(pkg);

console.log(`Wrapper package version: ${version}`);
console.log(`Native package version: ${nativeVersion}`);

// Update optionalDependencies
if (pkg.optionalDependencies) {
  console.log('\nUpdating optionalDependencies:');

  Object.keys(pkg.optionalDependencies).forEach(dep => {
    const oldVersion = pkg.optionalDependencies[dep];
    pkg.optionalDependencies[dep] = nativeVersion;

    if (oldVersion !== nativeVersion) {
      console.log(`  ${dep}: ${oldVersion} → ${nativeVersion}`);
    } else {
      console.log(`  ${dep}: ${nativeVersion} (unchanged)`);
    }
  });
  validate(pkg, wrapperOnly ? 'metadata' : 'native');

  // Write updated package.json
  fs.writeFileSync(PKG_JSON_PATH, JSON.stringify(pkg, null, 2) + '\n');
  console.log('\n✅ package.json updated');

  // The lockfile root repeats the optionalDependencies table; derive it from package.json here too.
  const LOCK_PATH = path.join(ROOT, 'package-lock.json');
  if (fs.existsSync(LOCK_PATH)) {
    const lock = JSON.parse(fs.readFileSync(LOCK_PATH, 'utf8'));
    const root = lock.packages && lock.packages[''];
    if (root && root.optionalDependencies) {
      for (const dep of Object.keys(pkg.optionalDependencies)) {
        if (dep in root.optionalDependencies) root.optionalDependencies[dep] = nativeVersion;
      }
      lock.version = version;
      root.version = version;
      fs.writeFileSync(LOCK_PATH, JSON.stringify(lock, null, 2) + '\n');
      console.log('\n✅ package-lock.json updated');
    }
  }
} else {
  console.log('\n⚠️  No optionalDependencies found in package.json');
}

// Update any existing platform packages in packages/ directory (full native release only).
const PACKAGES_DIR = path.join(ROOT, 'packages');

if (!wrapperOnly && fs.existsSync(PACKAGES_DIR)) {
  const dirs = fs.readdirSync(PACKAGES_DIR).filter(f => {
    const stat = fs.statSync(path.join(PACKAGES_DIR, f));
    return stat.isDirectory() && f !== 'template';
  });

  if (dirs.length > 0) {
    console.log('\nUpdating platform packages:');

    dirs.forEach(dir => {
      const pkgPath = path.join(PACKAGES_DIR, dir, 'package.json');

      if (fs.existsSync(pkgPath)) {
        const platformPkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
        const oldVersion = platformPkg.version;

        platformPkg.version = version;
        fs.writeFileSync(pkgPath, JSON.stringify(platformPkg, null, 2) + '\n');

        if (oldVersion !== version) {
          console.log(`  ${platformPkg.name}: ${oldVersion} → ${version}`);
        } else {
          console.log(`  ${platformPkg.name}: ${version} (unchanged)`);
        }
      }
    });

    console.log('\n✅ Platform packages updated');
  }
}

console.log('\n✅ Version synchronization complete!');
