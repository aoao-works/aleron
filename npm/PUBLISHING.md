# Publishing the npm package

The package is a launcher for the Aleron on PyPI with the same version, so publish to PyPI first. `version` in
`package.json` must match `pyproject.toml` (`tests/test_npm.py` checks it).

After the setup below, making a GitHub Release publishes to PyPI and then to npm (`.github/workflows/publish.yml`).

## Set up (once)

1. Publish the first version by hand, with an npm account that has two-factor authentication:

   ```sh
   npm login
   cd npm
   npm publish
   ```

2. Just before the next release, open <https://www.npmjs.com/package/aleron/access> and add a trusted publisher.
   npm drops it if it is not used within two days.

   | Field | Value |
   |---|---|
   | Publisher | GitHub Actions |
   | Organization or user | `aoao-works` |
   | Repository | `aleron` |
   | Workflow filename | `publish.yml` |
   | Environment name | `npm` |
   | Allowed actions | `npm publish` |

3. Turn the job on: `gh variable set NPM --body true`.
