## Documentation

Local build
```shell
uv run --extra docs zensical serve
```

## Release

1. Create and push git tag
```shell
git tag v0.3.1
git push origin --tags
```

Confirm the version number
```shell
python -m setuptools_scm
```

## Publish in PyPI

```shell
pip install twine
python setup.py sdist bdist_wheel

# Test PyPI
python -m twine upload --repository testpypi dist/*
```
