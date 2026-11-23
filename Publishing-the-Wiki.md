# Edit and publish the Wiki

The code and GitHub Wiki have separate Git repositories. Use the **Edit** button on the [published Wiki](https://github.com/su394611-del/Distributed-Data-Parallel-Processing/wiki), or clone the Wiki to update several pages together.

```sh
git clone https://github.com/su394611-del/Distributed-Data-Parallel-Processing.wiki.git
cd Distributed-Data-Parallel-Processing.wiki
```

Edit the relevant Markdown files. Review the diff and preview Mermaid diagrams on GitHub after publishing. You need write access to push.

```sh
git diff
git add -- Home.md
git commit -m "Update wiki home"
git push
```

The example stages `Home.md`. Substitute the filenames you edited. Make code or GitHub Pages changes in the [project repository](https://github.com/su394611-del/Distributed-Data-Parallel-Processing).
