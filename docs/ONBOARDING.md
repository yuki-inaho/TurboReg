# LLMオンボーディングサマリー

この文書は、TurboRegリポジトリに参加するLLMエージェント向けの初期資料です。作業時は、ここに記載した現状と実ファイルの内容が一致しているかを確認し、コード変更後は関連する検証結果を更新してください。

## 1. プロジェクト概要と目的

- **プロジェクト名称・領域:** TurboReg。3D点群対応点（point cloud correspondences）のロバストな剛体位置合わせを行う、LibTorch/C++実装とPythonバインディングのプロジェクトです。
- **最終成果物:**
  - TurboRegコア共有ライブラリ `libturboreg.so`
  - C++デモ `demo_cpp/demo_corr_fpfh`
  - Python拡張モジュール `turboreg_gpu` と `TurboRegGPU` クラス
  - `demo_py/` の3DMatch／FPFH実験・可視化スクリプト
- **ビジネス背景・価値:** 学習モデルを使わず、対応点から高速かつロバストに剛体変換を推定します。READMEでは3DMatch・KITTI等での評価と、CPU／GPUを意識したプロジェクト方針が説明されていますが、現行の`TurboRegGPU`経路はCUDA前提です。主な技術的価値は、既存のPyTorch処理系からGPU上で登録処理を呼び出せることです。
- **現時点の進捗サマリ:** pixi環境を追加済みです。`pixi install`でPython 3.11、CUDA 11.8系PyTorch、Eigen、CMake等を導入でき、`pixi run install-python`でPython拡張をビルドできます。現環境ではimport、GPUスモーク実行、CMakeのC++ビルド、CMake版Pythonバインディングのビルドを確認済みです。VGGT初期poseを使う逐次登録と、未マスク全画面RGB-D点群の融合スクリプトを追加しています。

## 2. クリティカルな要求・制約

> 以下は、実装・ビルド・ドキュメント変更時に壊してはいけないラインです。

- `turboreg_gpu.TurboRegGPU` と `run_reg(kpts_src, kpts_dst)` のPython API名・引数順を維持してください。Pybind11の実体は `bindings/pybinding.cpp` です。
- 現行アルゴリズムは `torch::kCUDA` を直接使用するため、登録処理にはCUDA対応PyTorchとCUDA Tensorが必要です。CPU Tensorだけで動作することを保証してはいけません。
- 対応点入力は基本的に同じ件数の`N x 3`浮動小数Tensorとして扱います。`max_N`による切り詰めや`num_pivot`の上限を変更する場合は、アルゴリズムとデモの前提を確認してください。
- pixiの基準環境は `pixi.toml` と `pixi.lock` で管理します。現在のlock済みPyTorchは2.5.1、CUDAランタイムは11.8系です。依存を更新したらlockファイルと検証結果を同じ変更として確認してください。
- Python拡張はカスタム`.cu`カーネルを持たないため、`bindings/setup.py`では`CppExtension`を使用します。Python拡張のビルド自体に`nvcc`は不要ですが、実行時にはCUDA対応PyTorchが必要です。
- CMakeのC++ビルドはホストのCUDA toolkitを必要とします。pixiタスクの既定値はこの環境のRTX 4090向けcompute capability 8.9です。別GPU向けに変更する場合は`pixi.toml`の値を明示的に更新してください。
- `run_reg`の戻り値は現行実装ではCPU上の4x4 `torch.Tensor`です。GPU Tensorが返ると決めつけず、利用側で必要に応じて`.cuda()`等を行ってください。
- 大規模なデータセット、モデル性能、外部公開資料を変更する際は、依頼範囲と既存READMEの記述を確認し、未検証の性能値を追加しないでください。

## 3. 参照すべき合意済み資料

新任エージェントは作業開始前に、まずREADME、pixi定義、対象のビルド／バインディング実装を確認してください。

| 種別 | ファイル/リンク | 概要・用途 |
|------|------------------|------------|
| 要求定義書 | `README.md` | プロジェクトの目的、Python API、C++ビルド、デモ、実験方法の一次資料です。独立した要求定義書はありません。 |
| 要件定義書 | `pixi.toml`, `pixi.lock` | 再現可能なPython／CUDA／C++依存、pixiタスク、lock済みバージョンを定義します。 |
| WBS / 進捗 | なし（リポジトリ内にWBSは未配置） | 進捗を新設する場合は、完了条件・検証コマンド・未解決事項を併記してください。 |
| テスト資産 | `tests/test_smoke.py`, `demo_data/`, `demo_py/`, `pixi.toml`の検証タスク | チェックイン済み対応点を使うpytest smoke test、Pythonデモ、import検証・ビルド検証に使用します。 |
| 既知課題リスト | なし（リポジトリ内に課題一覧は未配置） | 課題を発見したら、再現手順・影響範囲・回避策・修正状況を作業記録またはIssueに残してください。 |
| コア実装 | `turboreg/include/`, `turboreg/src/` | 剛体変換、対応点評価、モデル選択、TurboReg本体の実装です。 |
| Pythonバインディング | `bindings/pybinding.cpp`, `bindings/setup.py` | Pybind11公開APIとPyTorch C++拡張のビルド定義です。 |
| VGGT逐次整列 | `demo_py/sequential_vggt_registration.py`, `tests/test_sequential_vggt_registration.py` | VGGT poseを初期値にした隣接点群対応生成、TurboReg補正、安全ガード、実データsmokeです。 |
| 未マスクRGB-D融合 | `demo_py/fuse_unmasked_vggt_rgbd.py`, `tests/test_fuse_unmasked_vggt_rgbd.py` | RGBとRGB整列depthの全有効画素をVGGT初期poseで融合する、マスク不要のスモーク可能な経路です。 |
| CMakeビルド | `CMakeLists.txt`, `turboreg/CMakeLists.txt`, `bindings/CMakeLists.txt` | コア、C++デモ、CMake版Pythonモジュールのビルド定義です。 |

## 4. タスク境界（任せること / 任せないこと）

### 任せるタスク

- pixi依存、ビルドタスク、README、オンボーディング資料の整備。
- Pythonバインディング、CMake、デモの再現可能なビルドと、import／スモーク検証の追加・改善。
- 既存コードの不一致やビルドエラーの調査。ただし、変更前後の再現コマンドと影響範囲を記録してください。
- 小さく再現可能なテストデータを使ったAPI確認、既存デモの実行確認、ドキュメントと実装の差分監査。

### 任せないタスク

- 明示的な要求なしに登録アルゴリズム、閾値、評価指標、公開APIの意味を変更すること。
- 外部データセットのダウンロード、既存の`demo_data/`の置換、性能値の再計算・書き換えを、依頼範囲を確認せずに行うこと。
- CUDA対応をCPU対応として見せるための無断変更、またはGPU依存を隠したドキュメント変更。
- secrets、GitHubトークン、個人情報をコード・ログ・ドキュメントへ記録すること。
- コミット、push、Issue／PR作成などの外部状態変更を、依頼されていない状態で行うこと。

## 5. インタラクション方針

- **回答スタイル:** ユーザーの言語に合わせた簡潔な日本語を基本とし、ファイルパス・コマンド・検証結果は正確に記載します。必要な場合は見出しと箇条書きを使います。
- **回答手順:** 前提と対象範囲 → 実ファイル／コマンドによる証拠 → 変更内容 → 検証結果 → 残課題の順で報告します。
- **禁止事項・注意:** 未確認の成功を断定しないこと。特に、GPUがあること、CPU実行に対応していること、性能が改善したことを、実行証拠なしに主張しないでください。作業範囲を広げる場合は先に明示してください。
- **秘匿情報の扱い:** トークン、秘密鍵、環境変数の秘密値、個人情報は読み出し・記録・コミットしません。必要な認証確認では、値そのものではなく成功／失敗だけを扱います。

## 6. 試行タスク（オンボーディング演習）

以下を順番に実施すると、環境・ビルド・Python APIの理解を確認できます。

1. **環境確認:** `pixi install --locked` と `pixi run verify-import` を実行し、PyTorchのバージョン、CUDA利用可否、`turboreg_gpu`のロード先を記録する。
2. **pytestスモーク:** `pixi run smoke-test`を実行する。`tests/test_smoke.py`が`demo_data/000_fpfh_kpts_src.txt`と`000_fpfh_kpts_dst.txt`の先頭256組を使い、CUDA実行、4x4形状、有限値を検証する。
3. **C++ビルド確認:** `pixi run build-cpp`を実行し、`build_cpp/demo_cpp/demo_corr_fpfh`が生成されることを確認する。別GPU環境では、先に`pixi.toml`の`CMAKE_CUDA_ARCHITECTURES`とCUDA compiler設定を確認する。
4. **VGGT逐次整列smoke:** `TURBOREG_VGGT_SMOKE_SESSION`と`TURBOREG_VGGT_SMOKE_ALIGNMENT`を設定し、`pixi run python -m pytest -q -m real_data -s tests/test_sequential_vggt_registration.py`を実行する。先頭3フレームの対応生成、TurboReg補正、融合PLY、pose NPZを確認する。
5. **未マスクRGB-D融合smoke:** `VGGT_RGBD_FUSION_SMOKE_SESSION`と`VGGT_RGBD_FUSION_SMOKE_POSES`を設定し、`pixi run python -m pytest -q -m real_data -s tests/test_fuse_unmasked_vggt_rgbd.py`を実行する。2フレームの全画面RGB-D点群、VGGT初期pose、voxel融合PLYを確認する。

## 7. 運用ルール・変更管理

- **ドキュメント更新時の記載ルール:** 実装の現在状態、対象ファイル、実行したコマンド、結果、未検証事項を記載します。性能値や互換性は根拠となるデータ・環境を併記します。
- **TBDの扱い:** 不明点を推測で埋めず、`TBD`または「未配置／未確認」と明記します。解消時は確認方法と日付またはコミットを追記します。
- **レビュー/承認フロー:** 変更前に対象範囲と既存差分を確認し、変更後に`git diff --check`、関連ビルド、import／スモークテストを実行します。外部pushやPR作成は依頼者の明示的な依頼後に行います。
- **その他の運用ルール:** `pixi.toml`を変更したら`pixi.lock`の更新要否を確認し、依存を固定する場合は`pixi install --locked`で再現性を確認します。ビルド生成物はコミットせず、`.gitignore`の対象に保ちます。

---

### 付録: 参考情報

- **主要リポジトリ/ディレクトリ:** リポジトリルート（GitHubのリモート設定を参照）。
- **代表的なコマンド:**
  - `pixi install`
  - `pixi run install-python`
  - `pixi run verify-import`
  - `pixi run smoke-test`
  - `pixi run build-cpp`
  - `git diff --check`
- **依存ライブラリ:** Python 3.11、PyTorch 2.5.1／CUDA 11.8、Eigen、pybind11、CMake、Ninja、NumPy、Open3D、scikit-learn、tyro。厳密な解決結果は`pixi.lock`を参照してください。
- **連絡先/責任者:** リポジトリ内に担当者・連絡先の正式な運用情報はありません。GitHubリポジトリの管理者・Issue・PRを一次窓口としてください。
