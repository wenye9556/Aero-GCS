# EJOR 投稿包清单（Research paper）

- **目标期刊**：European Journal of Operational Research（Elsevier）
- **投稿系统**：Editorial Manager
- **文章类型**：Research paper
- **通讯作者**：Mingyang Pei（mingyang@scut.edu.cn）
- **来源主稿**：`paper/manuscript.tex`
- **生成器**：`journal-submission-package`（本清单和 `UPLOAD_PACKAGE/` 为自动生成，投稿前请人工核对）

## 包内文件

| 文件 | 说明 |
|---|---|
| `00_投稿清单_MANIFEST.md` | 本清单 |
| `01_Manuscript.pdf` / `01_Manuscript.tex` | 主稿 PDF / TeX |
| `02_Manuscript_LaTeX_Source.zip` | 完整 LaTeX 源码（tex + bib + 图 + 辅助材料） |
| `03_Highlights.pdf` / `03_Highlights.tex` | Highlights |
| `04_Cover_Letter.pdf` / `04_Cover_Letter.tex` | Cover Letter |
| `05_Title_Page_with_Author_Details.pdf` / `05_Title_Page_with_Author_Details.tex` | Title Page with Author Details |
| `06_Declaration_of_Competing_Interest.pdf` / `06_Declaration_of_Competing_Interest.tex` | Declaration of Competing Interest |
| `07_Figures_for_EM_upload/` | 正文图件，供投稿系统逐图上传 |
| `08_Supplementary_Materials/` + `08_Supplementary_Materials.zip` | Supplementary Materials 文件夹与 zip |

## 压缩包与源码

- 主文源文件展开数量：1
- 引用文献条目：65 条 BibTeX 条目（其中 60 条被正文引用）
- 图件文件：7

## 编译与校验

- 主文页数：34
- 补充材料页数：19
- 摘要词数：主稿源文件约 226（投稿元数据约 227） / 限制：250（按空格分词；低于上限）
- 关键词：5 个 / 限制：5（首个关键词选自 EJOR 官方关键词表：Logistics，并作为 Section/Category）
- Highlights：5 条，长度 [81, 80, 80, 81, 84]；限制 5 条、每条 ≤85 字符

## 投稿后台操作顺序

1. 进入目标期刊投稿系统，选择正确的 Article Type。
1. `01_Manuscript.pdf` → Manuscript
2. `02_Manuscript_LaTeX_Source.zip` → LaTeX Source（如系统要求源码）
3. `03_Highlights.pdf` 与可编辑 `03_Highlights.tex` → Highlights
4. `04_Cover_Letter.pdf` → Cover Letter
5. `05_Title_Page_with_Author_Details.pdf` → Title Page
6. `06_Declaration_of_Competing_Interest.pdf` → Declaration of Interest
7. `07_Figures_for_EM_upload/` → Figure（逐个上传）
8. `08_Supplementary_Materials/supplementary_material.pdf` → Supplementary Material

## 投稿前人工核对

- [ ] 目标期刊的 Guide for Authors 与投稿系统页面已核对（profile 中的字数/页数/Highlights 限制可能过时）。
- [ ] 作者顺序、单位、通讯作者、邮箱、ORCID 已确认。
- [ ] 基金号、致谢、CRediT 贡献、Competing Interest、Data availability 已填写并属实。
- [ ] Cover Letter 中的 problem / approach / findings / fit 与主稿一致。
- [ ] 图中文字、分辨率、矢量/位图格式满足摘要与上传要求。
- [ ] 中文稿/内部文件未进入上传包；敏感路径、密钥、临时文件未打入 zip。
