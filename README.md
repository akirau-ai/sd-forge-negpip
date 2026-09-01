# SD Forge Negative Prompt in Prompt
This is an Extension for Forge [Classic](https://github.com/Haoming02/sd-webui-forge-classic/tree/classic) / [Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo), which implements **NegPip**, allowing you to give words a negative emphasis inside the positive prompt field to suppress a concept, or vice versa.

> [!IMPORTANT]
> Only **SD1** and **SDXL** are supported<br>
> 🔥 **New:** Now supports **Anima**

## How to Use

- add `(foo:-1.0)` in the `positive prompt` to **remove** a concept
- add `(bar:-1.0)` in the `negative prompt` to **enforce** a concept

## Notes for Neo

- This fork reinitializes NegPiP at `before_hr()` when the active model type changes between the first pass and hires pass.
- This is intended to support workflows such as `Anima -> SDXL hires.fix` on Forge Neo without keeping the Anima patch active for the hires pass.
- In the specific `Anima -> SDXL hires.fix` path, simple round-bracket weight syntax is clamped to `±1.3` before hires reinitialization.
  - Example: `(foo:1.8)` becomes `(foo:1.3)`, `(foo:-1.8)` becomes `(foo:-1.3)`
  - Only simple round-bracket weight syntax is affected. Tags such as `<lora:foo:1.8>` are ignored.
- On Forge Neo, JPEG metadata is corrected immediately before saving so that the regular Prompt / Negative prompt entries use the finalized per-image prompts. This does not modify the prompts used for generation.

## Neo向けメモ

- この fork では、first pass と hires pass の間で使用モデルの種類が変わった場合、`before_hr()` で NegPiP を再初期化します。
- これは Forge Neo での `Anima -> SDXL hires.fix` のような構成を想定したもので、hires pass で Anima 用パッチを引きずらないようにするための処理です。
- `Anima -> SDXL hires.fix` の場合に限り、hires 再初期化の前に、単純な丸括弧の重み構文を `±1.3` に clamp します。
  - 例: `(foo:1.8)` は `(foo:1.3)` に、`(foo:-1.8)` は `(foo:-1.3)` になります
  - 対象は単純な丸括弧の重み構文のみです。`<lora:foo:1.8>` のようなタグは変更しません。
- Forge Neoでは、JPEG保存直前にメタデータを補正し、通常のPrompt / Negative promptへ画像ごとの確定済みプロンプトを記録します。生成に使うプロンプト自体は変更しません。

## Examples

<table>
    <tr>
        <th>Base</th>
        <th><code>(aqua hair:-1.0)</code><br>in <b>Positive</b> Prompt</th>
        <th><code>(aqua hair:1.5)</code><br>in <b>Negative</b> Prompt</th>
    </tr>
    <tr>
        <td><img src="./img/off.webp" width=256></td>
        <td><img src="./img/negpip.webp" width=256></td>
        <td><img src="./img/neg.webp" width=256></td>
    </tr>
</table>

- **Full Prompts**

```
masterpiece, best quality, high quality, 1girl, solo, hatsune miku, vocaloid, casual, looking at viewer, smile, simple background, white background,
anime screenshot, anime coloring, screencap, flat color, masterpiece, best quality, very aesthetic, absurdres, aesthetic, detailed, beautiful color, amazing quality, highres, safe
Negative prompt: (signature), worst quality, bad quality, low quality, text, name, watermark, (hdr, cinematic, high contrast), logo, username, bad anatomy, bad proportions, extra limbs, extra digit, extra legs, extra legs and arms, disfigured, missing arms, too many fingers, fused fingers, missing fingers, unclear eyes, censored
```
