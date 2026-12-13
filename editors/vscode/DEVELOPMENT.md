# Developing and publishing the VS Code extension

`README.md` is the page people see on the Marketplace. Notes for maintainers go here; this file is not packaged.

## Build and install

The extension has no dependencies: `extension.js` runs `python -m aleron check --json` on open and save, and
`findings.js` turns its output into diagnostics (`tests/test_vscode.py` runs both under Node.js with a stand-in for
`vscode`). `build_vsix.py` packages it with the Python standard library, so `vsce` is not needed:

```sh
python editors/vscode/build_vsix.py
code --install-extension editors/vscode/aleron-<version>.vsix
```

Then reload the VS Code window.

## Change the icon

`make_icons.py` holds the shapes and colours, and writes `icons/aleron-light.svg`, `icons/aleron-dark.svg`,
`images/icon.png` and `docs/images/aleron-logo.svg`. The PNG needs PyMuPDF (`pip install pymupdf`).

The Marketplace rejects SVG images in the README, and loads images from `main` on GitHub: push an image before
publishing a README that uses it.

## Publish a new version

1. Change `version` in `package.json` and commit it to `main`.
2. Push a tag `vscode-v<version>`:

   ```sh
   git tag vscode-v0.1.2
   git push origin vscode-v0.1.2
   ```

The workflow `.github/workflows/publish-vscode.yml` builds the package and publishes it. It stops if the tag and
`package.json` disagree. To build and check without publishing, run it by hand from the Actions tab.

Do not make a GitHub Release from a `vscode-v` tag: any release starts `publish.yml`, which publishes to PyPI.

## Set up publishing (once)

No token is stored anywhere. Both registries use Trusted Publishing: they accept an upload because it comes from
this workflow in this repository.

### VS Code Marketplace

1. On the [publisher page](https://marketplace.visualstudio.com/manage), create the publisher `aoao-works`. The ID
   must match `publisher` in `package.json` and cannot be changed later.
2. Build the package and upload the first version there by hand.
3. Open the publisher, then **Trusted Publishing** > **Create**:

   | Field | Value |
   |---|---|
   | Policy name | `Release workflow` |
   | Repository owner | `aoao-works` |
   | Repository | `aleron` |
   | Workflow | `publish-vscode.yml` |
   | Environment | `vscode-marketplace` |

### Open VSX (Cursor, VSCodium and others)

The job is skipped until the repository variable `OPEN_VSX` is `true`.

1. Sign in to [open-vsx.org](https://open-vsx.org) with GitHub, link an Eclipse account and sign the Publisher
   Agreement.
2. Create an access token there and publish the first version with it:

   ```sh
   npx ovsx create-namespace aoao-works -p <token>
   npx ovsx publish editors/vscode/aleron-<version>.vsix -p <token>
   ```

3. [Claim the namespace](https://github.com/EclipseFdn/open-vsx.org/issues/new/choose). Trusted Publishing needs
   its owner.
4. In **Settings** > **Trusted Publishers**, add `aoao-works` / `aleron` / `publish-vscode.yml`, environment
   `open-vsx`.
5. Delete the token, and turn the job on: `gh variable set OPEN_VSX --body true`.
