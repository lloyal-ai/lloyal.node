/** The one reader of the native release version from package.json. */
function nativeVersionOf(pkg) {
  return pkg.nativeVersion ?? pkg.version;
}
module.exports = { nativeVersionOf };
