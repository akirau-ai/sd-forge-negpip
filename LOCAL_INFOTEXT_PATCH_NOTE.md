# `modules/processing.py` ローカル修正に関する注意 / Local Patch Notice

更新日 / Last updated: 2026-07-30

## 日本語

### 概要

このリポジトリのローカルブランチには、リモートの `origin/neo` には存在しない
`modules/processing.py` の修正が含まれています。

- ローカル修正コミット: `d9ed709f` (`Use finalized prompts for infotext`)
- 比較時点のリモート: `origin/neo` at `4e94f1fd`
- 対象関数: `process_images_inner()`
- 対象箇所: `infotext()` に渡す Prompt / Negative prompt の選択

この差分は意図的なローカル修正です。リモート更新時に誤って削除しないでください。

### 修正の目的

生成処理中に NegPiP などの拡張が現在のバッチ用の `p.prompts` または
`p.negative_prompts` を加工すると、INFOTEXT の通常 `Prompt` と
`Hires prompt` が一致しないように見える場合がありました。

画像生成や Hires.fix 自体を変更する修正ではありません。INFOTEXT に記録する
通常 Prompt / Negative prompt の参照元だけを、画像ごとの確定済み配列へ変更しています。

### ローカルで維持している処理

現在のバッチに対応する確定済みプロンプトを、既存の全画像配列から取得します。

```python
infotext_prompts = p.all_prompts[n * p.batch_size : (n + 1) * p.batch_size]
infotext_negative_prompts = p.all_negative_prompts[n * p.batch_size : (n + 1) * p.batch_size]
```

通常の INFOTEXT 作成では、以下の参照元を使用します。

```python
return create_infotext(
    p,
    infotext_prompts,
    p.seeds,
    p.subseeds,
    use_main_prompt=use_main_prompt,
    index=index,
    all_negative_prompts=infotext_negative_prompts,
)
```

リモート版の元の処理は、代わりに `p.prompts` と `p.negative_prompts` を直接渡します。

### 将来競合した場合

競合箇所が `process_images_inner()` 内の `def infotext(...)` 周辺であり、次の参照元の
どちらを使うかが競合原因になっている場合、このローカル修正が原因です。

- ローカル側: `infotext_prompts` / `infotext_negative_prompts`
- リモート側: `p.prompts` / `p.negative_prompts`、またはリモートで新設された同等処理

競合解消時は、まず新しいリモート版がすでに「確定済みプロンプトを INFOTEXT に渡す」
処理を実装しているか確認してください。

1. リモート側に同等以上の対策がある場合は、リモート側の新実装を優先し、このローカル処理を重複させないでください。
2. リモート側に対策がない場合は、新しい関数構造に合わせてこのローカル処理を残してください。
3. `save_prompt_comments` 分岐は別用途なので、その動作を維持してください。
4. 解消後は、通常生成と Hires.fix 生成の両方で、保存画像とギャラリー下の INFOTEXT を確認してください。

この修正では `p.prompts` 自体を書き換えません。INFOTEXT 表示のためだけに
生成用プロンプトを復元・再代入する方式へ変更しないでください。

### NegPiP拡張側の互換処理

NegPiP拡張にも、Forge Neo向けのJPEG保存コールバックを実装しています。生成JPEGを
保存する直前に、既存INFOTEXTの通常Prompt / Negative prompt部分だけを、
`p.all_prompts` / `p.all_negative_prompts`にある画像ごとの確定済み内容へ置換します。

この処理は生成用プロンプトを書き換えず、`create_infotext()`のラップも行いません。
PNGとWebPは変更しません。また、置換前に画像のSeedを照合するため、グリッドの
メタデータを現在バッチの画像として誤補正しません。

---

## English

### Summary

The local branch contains an intentional change to `modules/processing.py` that is not
present in the remote `origin/neo` branch.

- Local patch commit: `d9ed709f` (`Use finalized prompts for infotext`)
- Remote revision at the time of comparison: `origin/neo` at `4e94f1fd`
- Affected function: `process_images_inner()`
- Affected behavior: selection of Prompt / Negative prompt passed to `infotext()`

Do not remove this difference accidentally while integrating future remote updates.

### Purpose of the patch

Extensions such as NegPiP may transform the current batch values in `p.prompts` or
`p.negative_prompts` during generation. This could make the regular `Prompt` and
`Hires prompt` entries appear inconsistent in INFOTEXT.

This patch does not change image generation or Hires.fix processing. It only changes
the source used for the regular Prompt / Negative prompt recorded in INFOTEXT, using
the finalized per-image prompt arrays instead.

### Local behavior that must be preserved

The finalized prompts for the current batch are selected from the existing full-image
arrays:

```python
infotext_prompts = p.all_prompts[n * p.batch_size : (n + 1) * p.batch_size]
infotext_negative_prompts = p.all_negative_prompts[n * p.batch_size : (n + 1) * p.batch_size]
```

The normal INFOTEXT path then uses those values:

```python
return create_infotext(
    p,
    infotext_prompts,
    p.seeds,
    p.subseeds,
    use_main_prompt=use_main_prompt,
    index=index,
    all_negative_prompts=infotext_negative_prompts,
)
```

The original remote implementation passes `p.prompts` and `p.negative_prompts`
directly instead.

### If a future merge conflict occurs

If the conflict is near `def infotext(...)` inside `process_images_inner()` and concerns
which prompt source is passed to `create_infotext()`, this local patch is the likely cause.

- Local side: `infotext_prompts` / `infotext_negative_prompts`
- Remote side: `p.prompts` / `p.negative_prompts`, or a new equivalent remote implementation

Before resolving the conflict, check whether the updated remote code already provides
an equivalent mechanism that passes finalized prompts to INFOTEXT.

1. If the remote implementation already provides an equivalent or better fix, keep the new remote design and do not duplicate this local logic.
2. If the remote implementation does not provide the fix, adapt and retain this local behavior in the updated function structure.
3. Preserve the separate `save_prompt_comments` branch and its behavior.
4. After resolving the conflict, verify INFOTEXT in both saved images and the gallery output for normal and Hires.fix generation.

This patch does not modify `p.prompts` itself. Do not replace it with a design that
restores or reassigns generation prompts solely for display purposes.

### NegPiP extension-side compatibility

The NegPiP extension also contains a Forge Neo JPEG save callback. Immediately before
a generated JPEG is written, it replaces only the regular Prompt / Negative prompt
header in the existing INFOTEXT with the finalized per-image values from
`p.all_prompts` / `p.all_negative_prompts`.

The callback does not modify generation prompts, does not wrap `create_infotext()`,
and does not alter PNG or WebP files. It checks the image seed before replacement so
that grid metadata is not treated as metadata for the current batch image.
