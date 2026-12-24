/**
 * The binding's peers must admit the set it ships beside — no GPU, no network.
 * tsx + node:assert (the repo's test convention; run via `npm run test:unit`).
 *
 * dist/index.js re-exports values from @lloyal-labs/sdk, so it is a real peer.
 * A plain range (`>=3.0.0`) never admits a prerelease: semver matches a
 * prerelease only when a comparator names that exact major.minor.patch with a
 * prerelease tag. So the alpha sets (sdk 5.0.0-alpha.N and 6.0.0-alpha.N) fail every
 * `npm install` that pinned it beside this binding — the scaffold's own install
 * included — until the range named the tuple. Checked with the semver library
 * npm resolves with.
 */
import { strict as assert } from 'node:assert';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { satisfies } from 'semver';

// CommonJS on purpose: tsconfig.test.json compiles the tests as CommonJS, so
// `__dirname`, not `import.meta.url` — the compile gate, not tsx, is the judge.
const pkg = JSON.parse(readFileSync(join(__dirname, '..', 'package.json'), 'utf8')) as {
  peerDependencies: Record<string, string>;
};
const peers = pkg.peerDependencies;

/**
 * The binding implements the native contract shared by SDK 5.x and 6.x, so
 * its peer range names exactly those two major lines: an unbounded range
 * would pair it with majors whose native contract it does not implement.
 */
const ADMITS: Record<string, string[]> = {
  '@lloyal-labs/sdk': ['5.0.0-alpha.1', '5.0.0', '5.9.9', '6.0.0-alpha.1', '6.0.0', '6.1.0', '6.9.9'],
};
const REFUSES: Record<string, string[]> = {
  '@lloyal-labs/sdk': ['3.1.0', '4.0.0', '7.0.0'],
};
for (const [name, versions] of Object.entries(ADMITS)) {
  assert.ok(peers[name], `${name} is declared as a peer`);
  for (const v of versions) {
    assert.ok(satisfies(v, peers[name]), `${name} "${peers[name]}" admits ${v}`);
  }
}
for (const [name, versions] of Object.entries(REFUSES)) {
  for (const v of versions) {
    assert.ok(!satisfies(v, peers[name]), `${name} "${peers[name]}" refuses ${v}`);
  }
}
// The trap, stated: a plain range excludes the prerelease this set is made of.
assert.equal(satisfies('6.0.0-alpha.3', '>=5.0.0'), false);
console.log('peers-unit: ok');
