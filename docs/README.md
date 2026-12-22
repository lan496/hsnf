## Documentation

Local build
```shell
uv run --extra docs zensical serve
```

## Release

[tagpr](https://github.com/Songmu/tagpr) prepares releases.
Each push to `main` opens or updates a release pull request for the next patch version.
Add the `tagpr:minor` or `tagpr:major` label to it for a minor or major release.
Merging it tags the merge commit, and `.github/workflows/deploy.yml` publishes that tag to PyPI and creates the GitHub Release.

To publish an existing tag again, run the deploy workflow manually with the tag as input.
