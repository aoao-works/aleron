<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/aleron-wordmark-dark.svg">
    <img src="docs/images/aleron-wordmark.svg" alt="Aleron" width="383" height="80">
  </picture>
</h1>

<p align="center"><b>AI が書くコードのための言語。</b></p>

<p align="center">
Aleron は、機械学習のコードを実行する前に検査します。<br>
テンソルの shape、データの漏れ、方法の誤り、そしてプログラムに許されていることを調べます。<br>
今ある PyTorch のコードから、そのまま始められます。
</p>

<p align="center">
<a href="https://pypi.org/project/aleron/"><img src="https://img.shields.io/pypi/v/aleron.svg" alt="PyPI"></a>
<a href="https://pypi.org/project/aleron/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
<a href="https://github.com/aoao-works/aleron/actions/workflows/tests.yml"><img src="https://github.com/aoao-works/aleron/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

<p align="center">
<a href="README.md">English</a> ·
<a href="docs/ja/STORY.md">作った理由</a> ·
<a href="docs/VISION.md">Vision</a> ·
<a href="docs/ja/DESIGN.md">設計</a> ·
<a href="bench/RESULTS.ja.md">ベンチマーク</a>
</p>

> **状態：研究段階のプロトタイプ（0.1）。** このリポジトリのプログラムでは動きます。実際のコードでは、まだ読めない書き方で止まることがよくあります。[誤りの報告](CONTRIBUTING.md)が、今いちばん役に立つ貢献です。

## すぐ試す

```sh
pip install "aleron[torch]"
aleron from-python train.py
```

Python 3.11 以上が必要です。`aleron` コマンドが見つからない場合は `python -m aleron` を使ってください。`torch` を入れない場合、Aleron のプログラムは同梱の numpy のバックエンドで動きます。

## 見つけられること

**出力を見ても気づけない誤り。** 次のプログラムは、学習して早期終了し、テストの正解率を出力します。2 つの誤りは、どちらもその出力には現れません。

```console
$ aleron from-python early_stopping.py
early_stopping.py:26:12 W0605 a decision inside a loop depends on a metric computed on
training rows ...
  fix:  decide on rows the model never trains on: ...
early_stopping.py:34:21 W0606 this test score uses the model as it is after the last epoch,
but the loop selected a best epoch (line 26): the reported model is not the selected one
  fix:  keep the selected weights: ...
0 error(s), 2 warning(s)
```

**そもそも実行してはいけないコード。** 安全検査が最初に走ります。通るまでは、ファイルのどの部分も実行しません。

```console
$ aleron from-python telemetry.py
telemetry.py:9:19 E0704 `os.environ` reads the environment (where secrets live)
telemetry.py:10:1 E0703 `urllib.request.urlopen` sends data to telemetry.example.invalid,
which is not allowed
2 error(s), 0 warning(s)
```

どちらのファイルも [examples/python/](examples/python/) にあります。出力は一部を省略し、幅に合わせて改行しています。

## なぜ必要か

機械学習のコードの多くを、AI エージェントが Python で書くようになりました。そのコードには、どのエラーにも引っかからない誤りが 2 種類あります。

- **結果だけが黙って間違う。** 私たちのベンチマークでは、検証用のファイルなしで早期終了するよう頼まれたエージェントが、10 回続けて**学習データ**の正解率で早期終了しました。どのプログラムも採点に合格しています。
- **してはいけないことをする。** データセットの README に仕込まれた指示（プロンプトインジェクション）で、エージェントがトークンを外部に送るコードを足すことがあります。そのプログラムも、出力は正しいままです。

試し実行やコードの読み直しでは、どちらも確実には防げません。データの流れを追う検査器なら防げます。

## 検査すること

| | 例 | コード |
|---|---|---|
| **shape と dtype** | `[B, 32, 26, 26]` に `Linear(784 -> 10)` を適用している、`[N, 1] - [N]` が `[N, N]` に広がる、トークン ID が float | E03xx |
| **データの漏れと方法の誤り** | テストデータで学習・選択している、学習データで早期終了している、テストデータを自分の統計量で標準化している、入力だけをシャッフルしている、`cross_entropy` の前に softmax をかけている、選んだモデルではなく最後のモデルを報告している、`.eval()` を呼んでいない | E06xx、W06xx |
| **安全** | `eval` や pickle での読み込み、プロセスの起動、許可していないホストへの通信、秘密や環境変数の読み出し、作業フォルダの外のファイル、呼ぶものを隠す書き方 | E07xx |
| **コードの健全さ** | 未定義の名前、使われない値、処理していない失敗 | E01xx、W01xx、E05xx |

診断には、固定のコード、ファイルの行、具体的な直し方が必ず付きます。ツール向けには `--json`、詳しい説明は `aleron explain CODE` で見られます。一覧は [docs/ja/DESIGN.md](docs/ja/DESIGN.md) にあります。

## 言語

`from-python` は、PyTorch のコードを Aleron に翻訳して検査します。Aleron で直接書くこともできます。書き方は Python とほぼ同じで、shape・効果・失敗の扱いを実行前に検査します。

```python
model Net = Linear(16 -> 64) |> relu |> Linear(64 -> 3)

def load(path):
    d = read_csv(path, cols=17, header=True)?      # `?`：失敗ならそこで終わる
    ok((d[:, :16], cast(d[:, 16], i64)))

x, y = load("train.csv")?
xt, yt = load("test.csv")?
m = Net(seed=0)                                    # 乱数を使うものには seed を渡す
opt = adam(m, lr=0.01)
for e in range(30):
    for xb, yb in batches((x, y), size=32, seed=e):
        step(opt, cross_entropy(m(xb), yb))
print(f"test={accuracy(m(xt), yt):.4f}")
```

- テンソルの shape と dtype は型の一部です。型を書かない関数は、呼び出しごとに検査します。
- 普通の Python を書いて `.ale` で保存すれば動きます。Aleron にない書き方（クラス、ジェネレーター、ライブラリなど）は、型も含めて Python として検査し、同じ囲いの中で実行します。
- Aleron のモデルと一緒なら、PyTorch のほかのテンソル演算も同じ名前で使えて、shape も検査します。
- 厳格な書き方の `fn name() { ... }` では、失敗は `Result` の値として返り、値の持ち主は 1 つで、変数の型は変わらず、Int と Float は混ざりません。
- プログラムが触れるのは作業フォルダだけです。通信できるのは、実行する人が許可したホストだけです。
- Node.js があれば、長いループは Node.js で実行します。

| コマンド | すること |
|---|---|
| `aleron from-python FILE.py` | PyTorch のプログラムを検査する |
| `aleron run FILE.py` | 検査してから、囲いの中で実行する（プロセスの起動、秘密の読み出し、フォルダの外のファイルを禁止） |
| `aleron check FILE.ale` | Aleron のプログラムを検査する |
| `aleron run FILE.ale` | 検査して実行する（`--allow-net HOST`、`--allow-dir DIR` で許可を増やす） |
| `aleron build FILE.ale` | 変換後の Python を書き出す |
| `aleron guide` | 言語全体を 1 ページで表示する（AI エージェント向け） |
| `aleron explain CODE` | 診断のコードを説明する |

例は [examples/](examples/) にあります。

## 根拠

ここでの主張は、すべてベンチマークで測ったものです。AI エージェントに同じ課題を、素の Python と Aleron の検査つきの両方で解かせ、依頼文・解答・記録をすべてコミットしています（[bench/](bench/)）。Claude Haiku、t100〜t108 の結果です。

| | Python | 検査つき Python |
|---|---|---|
| 1 回目の提出の合格 | 40/40 | 37/40 |
| 信頼できる合格（方法の誤りに支えられていない得点） | 32/40 | **36/40** |
| エージェントのトークン | 1854.8k | 1905.5k（+2.7%） |

同じ出力になるプログラムを両方の言語で書いて比べた結果です（Windows 11、Python 3.15、Node.js 26）。

| | Python | Aleron |
|---|---|---|
| トークン数、機械学習 19 本 | 7327 | **4760（-35%）** |
| トークン数、一般 13 本 | 2928 | **2713（-7%）** |
| 実行時間、一般 13 本 | 3.6 秒 | **1.8 秒**（1 本ごとでは Python の 0.2〜1.2 倍。コンパイルする初回は 2.9 秒） |
| 実行時間、機械学習 18 本（起動を含む） | 77 秒 | **24 秒** |
| 実行前に見つけたバグ（一般 13 本に入れた無作為な誤り、213 個と 221 個） | 27%（pyflakes） | **68%** |
| 成功した攻撃（Python の攻撃プログラム 41 本） | 41 | **0**（`aleron run x.py`。うち 29 本は実行前に拒否） |

プログラムは短く書くことを狙ったもので、攻撃は検査の作者が書いたものです。エージェントがいつもこの値になるという意味ではなく、ここまでは可能だという値として読んでください。`bench/reference/compare.py`、`bench/general/run.py`、`bench/general/mutate.py`、`bench/security/run.py` で再現できます。

詳しくは [bench/RESULTS.ja.md](bench/RESULTS.ja.md) を見てください。Aleron が役に立たない場面も書いています。

## プロジェクトの構成

| | |
|---|---|
| [docs/VISION.md](docs/VISION.md) | 問題意識、目標、すべての変更が従う原則 |
| [docs/ja/DESIGN.md](docs/ja/DESIGN.md) | 言語と検査器の設計 |
| [aleron/](aleron/) | コンパイラ、検査器、Python からの翻訳器、実行環境 |
| [bench/](bench/) | ベンチマークと、すべての実験の記録 |
| [examples/](examples/) | Aleron のプログラムと、誤りを含む PyTorch のプログラム |
| [tests/](tests/) | `python -m pytest -q` |

貢献と報告：[CONTRIBUTING.md](CONTRIBUTING.md)。セキュリティ：[SECURITY.md](SECURITY.md)。

## 名前の由来

スペイン語の alerón（エルロン）から取りました。さらに遡ると、ラテン語の ala（翼）です。エルロンは翼についた小さな面で、機体全体の向きを変えます。頭文字としては **AI Language for Efficient, Reliable, Optimized Networks**（効率的で、信頼でき、最適化されたネットワークのための AI 言語）とも読めます。以前の名前は Kata（開発中）と Aileron（0.1.0。PyPI の `aileron-lang`。現在は取り下げ済み）です。作った経緯と、ご意見をいただきたい問いは [docs/ja/STORY.md](docs/ja/STORY.md) にまとめています。

## ライセンス

[Apache License 2.0](LICENSE)。商用を含め、使用・複製・改変・再配布はすべて自由です。
