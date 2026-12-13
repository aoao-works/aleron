"""Package this extension as a .vsix with the Python standard library (no Node.js or vsce needed).

    python editors/vscode/build_vsix.py
    code --install-extension editors/vscode/aleron-<version>.vsix
"""
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

FILES = [
    "package.json",
    "extension.js",
    "findings.js",
    "README.md",
    "language-configuration.json",
    "syntaxes/aleron.tmLanguage.json",
    "icons/aleron-light.svg",
    "icons/aleron-dark.svg",
    "images/icon.png",
]

pkg = json.loads((HERE / "package.json").read_text(encoding="utf-8"))
repo = pkg["repository"]["url"]

# The same tags `vsce package` adds. VS Code suggests the extension for a file by its __ext_ tag.
languages = pkg["contributes"]["languages"]
extensions = [ext.lstrip(".") for lang in languages for ext in lang["extensions"]]
TAGS = [*pkg.get("keywords", []), *(f"__ext_{ext}" for ext in extensions)]

CONTENT_TYPES = """<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".json" ContentType="application/json"/>
  <Default Extension=".js" ContentType="application/javascript"/>
  <Default Extension=".vsixmanifest" ContentType="text/xml"/>
  <Default Extension=".md" ContentType="text/markdown"/>
  <Default Extension=".txt" ContentType="text/plain"/>
  <Default Extension=".svg" ContentType="image/svg+xml"/>
  <Default Extension=".png" ContentType="image/png"/>
</Types>
"""

MANIFEST = f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="{pkg['name']}" Version="{pkg['version']}" Publisher="{pkg['publisher']}"/>
    <DisplayName>{escape(pkg['displayName'])}</DisplayName>
    <Description xml:space="preserve">{escape(pkg['description'])}</Description>
    <Tags>{escape(','.join(TAGS))}</Tags>
    <Categories>{escape(','.join(pkg['categories']))}</Categories>
    <GalleryFlags>Public</GalleryFlags>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{escape(pkg['engines']['vscode'])}"/>
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="workspace"/>
      <Property Id="Microsoft.VisualStudio.Services.Links.Source" Value="{escape(repo)}"/>
      <Property Id="Microsoft.VisualStudio.Services.Links.Getstarted" Value="{escape(repo)}"/>
      <Property Id="Microsoft.VisualStudio.Services.Links.GitHub" Value="{escape(repo)}"/>
      <Property Id="Microsoft.VisualStudio.Services.Links.Support" Value="{escape(repo)}/issues"/>
      <Property Id="Microsoft.VisualStudio.Services.Links.Learn" Value="{escape(repo)}#readme"/>
      <Property Id="Microsoft.VisualStudio.Services.GitHubFlavoredMarkdown" Value="true"/>
      <Property Id="Microsoft.VisualStudio.Services.Content.Pricing" Value="Free"/>
    </Properties>
    <License>extension/LICENSE.txt</License>
    <Icon>extension/{pkg['icon']}</Icon>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>
  </Installation>
  <Dependencies/>
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/>
    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true"/>
    <Asset Type="Microsoft.VisualStudio.Services.Content.License" Path="extension/LICENSE.txt" Addressable="true"/>
    <Asset Type="Microsoft.VisualStudio.Services.Icons.Default" Path="extension/{pkg['icon']}" Addressable="true"/>
  </Assets>
</PackageManifest>
"""

out = HERE / f"{pkg['name']}-{pkg['version']}.vsix"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", CONTENT_TYPES)
    z.writestr("extension.vsixmanifest", MANIFEST)
    for name in FILES:
        z.write(HERE / name, f"extension/{name}")
    z.write(ROOT / "LICENSE", "extension/LICENSE.txt")
print("wrote", out)
