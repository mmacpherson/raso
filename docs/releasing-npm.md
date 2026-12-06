# Releasing to npm

The release workflow (`.github/workflows/release.yml`) publishes `@mmacpherson/raso` to npm on every `v*` tag, by
trusted publishing: no npm token is stored anywhere. [CONTRIBUTING.md](../CONTRIBUTING.md#releasing) has the release
checklist. This page covers two things:

- the npm settings that every release relies on (section 1);
- the one-time setup before the first release, which only the npm account owner can do (sections 2 to 4).

Agents do none of these steps. They create no token or environment, and they make no registry request.

The facts about npm below come from npm's documentation, read on 2026-12-06:

- [staged publishing](https://docs.npmjs.com/staged-publishing/);
- [trusted publishing](https://docs.npmjs.com/trusted-publishers/);
- [access tokens](https://docs.npmjs.com/about-access-tokens/) and
  [creating tokens](https://docs.npmjs.com/creating-and-viewing-access-tokens/);
- [`npm stage`](https://docs.npmjs.com/cli/v11/commands/npm-stage/);
- the [unpublish policy](https://docs.npmjs.com/policies/unpublish/).

Where they say nothing, this page says so.

## 1. What every release does

| Tag | npm version | dist-tag | GitHub release |
|---|---|---|---|
| `vX.Y.Z` | `X.Y.Z` | `latest` | normal |
| `vX.Y.Z-rc.N`, `-beta.N`, `-alpha.N` | the same | `next` | prerelease |

On a tag push, the `publish-npm` job runs as follows.

1. It runs in the `npm` environment with `id-token: write`.
2. It downloads the tarball that `build-npm` packed and `test-npm` tested, and checks its SHA-512.
3. It reads the registry's document for the package once:
   - **Version absent:** it publishes.
   - **Version present, with the same bytes and the dist-tag on it:** it succeeds without publishing.
   - **Version present with other bytes, or with the dist-tag elsewhere:** it fails and reports. It never moves a
     dist-tag; a wrong tag is fixed by hand with `npm dist-tag add @mmacpherson/raso@<version> <tag>`.
   - **Any other answer** (an error status, a network failure, a malformed document): it fails.
4. It runs the one publish command:

   ```
   npm publish ./mmacpherson-raso-<version>.tgz --access public --tag <dist-tag> --ignore-scripts
   ```

   npm authenticates the command by trusted publishing (OIDC) and attaches provenance.
5. It reads the document again, up to 5 times, 30 seconds apart, until the version and its tag are visible.

The registry requests the workflow makes itself are these, and only on a tag push, never in a dry run:

- `GET https://registry.npmjs.org/@mmacpherson%2fraso`, once before publishing and up to 5 times after.
- `GET https://pypi.org/pypi/raso/<version>/json`, once.

`npm publish` and the PyPI publishing action make their own authentication and upload requests.

### Settings every release needs (Mike, on GitHub)

1. **Settings → Environments → New environment**, named `npm`.
2. Under **Deployment branches and tags**, choose **Selected branches and tags** and add the tag rule `v*`.
3. Give the existing `pypi` environment the same `v*` tag rule.

With the rule in place, only a run for a `v*` tag can use either environment. The workflow's publishing jobs also
carry `if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')`, so a dry run
(`workflow_dispatch`) skips them before they reach an environment.

## 2. First publish: overview

The trusted publisher has these properties:

- **It needs a package that exists.** npm's `npm trust` command states "Package must exist", and the website form
  is assumed to require it too. `@mmacpherson/raso` does not exist yet.
- **It expires if unused.** "A newly created trusted publisher configuration must complete its first successful
  publish within 2 days." If that does not happen, "it expires and can no longer be used or edited."

So the name is created first by staging a throwaway bootstrap version. Then the trusted publisher is created, and the
real release follows straight away.

**The release version must not be staged.** npm keeps staged and published versions in one index, so a staged
`0.4.0` would block the workflow from publishing `0.4.0`. Approving it would make a local build the release, without
provenance. The bootstrap is therefore `0.0.0-bootstrap.0`, two small text files and no raso code.

**Staging a new name is a public act.** "When you stage a package that does not yet exist, npm publishes a
placeholder version of the package with the version `0.0.0-stage`. This placeholder version is publicly available,
but the staged version and its contents are not publicly available."

- From that moment, `@mmacpherson/raso` exists publicly with version `0.0.0-stage`.
- npm's pages do not say what the placeholder contains or which dist-tags it carries.
- A version identity, once used, can never be used again (unpublish policy).

**What you need:**

- npm CLI 11.20.0 or later (stage-only tokens) and Node 22.14.0 or later. npm's staged publishing needs at least
  11.15.0 and 22.14.0.
- 2FA enabled on the npm account.

The 2-day clock starts when the trusted publisher is created, step 6, and ends at a **successful publish**, not at the
tag push. So everything that can fail is done before step 6.

## 3. First publish: the steps

### Before the clock

**Step 1 (fable and Mike): the release commit is ready.** These PRs have merged in order:

1. the release-workflow PR;
2. the 0.4.0 version bump.

After the release-workflow PR merged, one dry run passed on `main`.

**Step 2 (Mike): the release dry run on the release commit.**

```sh
make release-check
```

It prints `passed: tag <sha>`. Keep that SHA; it is the commit you will tag.

**Step 2a (Mike): the GitHub environments.** Set them up as in section 1:

- `npm` created;
- `pypi` and `npm` both restricted to `v*` tags.

**Step 2b (Mike): local tools.**

```sh
node --version   # v22.14.0 or later
npm --version    # 11.20.0 or later
```

**Step 3 (Mike): stage the bootstrap.**

1. **Create a stage-only token** on npmjs.com: avatar → **Access Tokens** → **Generate New Token**, with these values:

   | Field | Value |
   |---|---|
   | Token name | `raso-bootstrap-stage` |
   | Bypass two-factor authentication | **unticked** |
   | Allowed IP ranges | empty |
   | Packages and scopes, Permissions | **Read and write (stage only)** |
   | Select packages | **Only select packages and scopes**, then `@mmacpherson` |
   | Organizations | no access |
   | Expiration | the earliest allowed (1 day) |

   Click **Generate Token** and copy it. Granular tokens cannot be made from the CLI.

2. **Write the bootstrap package** in an empty directory outside the repository:

   ```sh
   mkdir -p ~/raso-npm-bootstrap && cd ~/raso-npm-bootstrap
   cat > package.json <<'EOF'
   {
     "name": "@mmacpherson/raso",
     "version": "0.0.0-bootstrap.0",
     "description": "Placeholder that created the package name; use the latest release instead.",
     "license": "MIT",
     "repository": {
       "type": "git",
       "url": "git+https://github.com/mmacpherson/raso.git",
       "directory": "bindings/wasm/js"
     },
     "publishConfig": { "access": "public" }
   }
   EOF
   cat > README.md <<'EOF'
   # @mmacpherson/raso

   This version only created the package name. Install a real release: `npm install @mmacpherson/raso`.
   EOF
   npm pack --dry-run   # lists exactly package.json and README.md
   ```

3. **Stage it with the token.** The token is passed for this one command only; it is never saved to `~/.npmrc`.

   ```sh
   read -rs NPM_STAGE_TOKEN   # paste the token, press Enter
   npm stage publish --access public --tag bootstrap \
     --//registry.npmjs.org/:_authToken="$NPM_STAGE_TOKEN"
   unset NPM_STAGE_TOKEN
   ```

   Write down the stage ID that npm prints.

   The `--//registry.npmjs.org/:_authToken=…` option is npm's per-registry token setting given on the command line
   instead of in `~/.npmrc`. npm's staging pages do not show this form. If npm does not accept it, put the line
   `//registry.npmjs.org/:_authToken=<token>` in a file `stage.npmrc` in this directory, run
   `npm stage publish --access public --tag bootstrap --userconfig ./stage.npmrc`, then delete `stage.npmrc`.

4. **Revoke the token** at once: npmjs.com → **Access Tokens** → `raso-bootstrap-stage` → **Delete**.

**Step 4 (Mike): check what npm shows.**

- `https://www.npmjs.com/package/@mmacpherson/raso` exists and lists version `0.0.0-stage`.
- **Account settings → Staged Packages** shows `@mmacpherson/raso@0.0.0-bootstrap.0` with the `bootstrap` tag,
  pending. Only you can see it.

**Step 5 (Mike): last check before the clock.** Step 2's run is green for the SHA you will tag, and nothing else is
outstanding.

### The clock: 2 days from step 6 to a successful publish

**Step 6 (Mike): create the trusted publisher.** On the package page, open **Settings** and its trusted publisher
section, and choose **GitHub Actions**. npm's page names the fields, not the menu path.

| Field | Value |
|---|---|
| Organization or user | `mmacpherson` |
| Repository | `raso` |
| Workflow filename | `release.yml` |
| Environment name | `npm` |
| Allowed actions | `npm stage publish` (always on), and **tick `npm publish`**: the workflow publishes directly |

Save. npm does not check the form on saving. Afterwards the package's **Settings** shows the publisher with those
values.

If npm refuses the form because the package has only the placeholder, stop and see section 4.

**Step 7 (Mike), immediately:**

```sh
git tag v0.4.0 <sha from step 2>
git push origin v0.4.0
```

**Step 8 (the workflow).**

- The release run publishes `0.4.0` to `latest`. Its success is the first publish that validates the trusted
  publisher.
- The package page then shows `0.4.0` with its README, and `0.0.0-stage` still in the version list.
- npm's pages do not say how provenance is displayed. Check that the release shows it.
- If `publish-npm` fails in a way a rerun can fix, use **Re-run failed jobs** on the same run, within the window.

### After

**Step 9 (Mike): clean up.**

1. Remove the bootstrap stage on the website, signed in as usual: **Account settings → Staged Packages** → select
   `0.0.0-bootstrap.0` → **Reject**, then answer the 2FA prompt.

   The CLI alternative needs a fresh session, since the token is gone and an OTP is not a login:

   ```sh
   npm login
   npm stage reject <stage-id>   # prompts for the OTP
   npm logout
   ```

2. Optional: deprecate the placeholder with
   `npm deprecate @mmacpherson/raso@0.0.0-stage "placeholder; install a release"`. This needs `npm login`; the
   website has no deprecate button. Whether `0.0.0-stage` can be unpublished is not stated by npm, so leave it.

3. On the package's **Settings → Publishing access**, choose **Require two-factor authentication and disallow
   tokens**, then **Update Package Settings**. Trusted publishing is unaffected.

## 4. If something goes wrong

### The trusted publisher form refuses a placeholder-only package (step 6)

npm's pages make it very likely that the placeholder counts as an existing package, but they do not state it outright.
If the form refuses, the fallback is to approve the bootstrap, so that a real version exists. That is your decision at
that point, because it makes a public artifact:

- **What approving publishes.** Approve in **Account settings → Staged Packages** (2FA). This publishes
  `0.0.0-bootstrap.0` under the `bootstrap` dist-tag, which is fixed at staging. It is not tagged `latest`.
- **What stays public.**
  - The version identity `0.0.0-bootstrap.0` can never be reused.
  - Its two files have no provenance.
  - The bytes can be unpublished within 72 hours of publishing if nothing depends on it:
    `npm unpublish @mmacpherson/raso@0.0.0-bootstrap.0`, after `npm login`. That also removes its tag.
  - After 72 hours, unpublishing needs no dependents, under 300 downloads in the last week and a single maintainer.
- **Deprecation does not remove it.** `npm deprecate` leaves the version downloadable and its `bootstrap` tag in place.
  `npm dist-tag rm @mmacpherson/raso bootstrap` removes the tag.
- **Then continue at step 6.** Afterwards, unpublish the bootstrap within 72 hours if you can. Otherwise deprecate it
  and remove its tag.

### The 2-day window expires before a successful publish

- "If the configuration is not validated within 2 days, it expires and can no longer be used or edited."
- **What to do:**
  1. Delete the expired configuration in the package's **Settings → Trusted Publisher**.
  2. Create it again with the same values (step 6). That starts a new window.
  3. Then **Re-run failed jobs** on the release run, if the tag is already pushed, or push the tag.
- No version is used up and the package is not removed.
- A rerun reuses the run's artifacts only within 7 days of the run.

### A publishing job fails

- **Re-run failed jobs** on the same run. Each publisher compares first and uploads only what is missing:
  - PyPI compares per file by SHA-256;
  - npm compares the version's integrity and dist-tag;
  - the GitHub release compares its assets by SHA-256 and never replaces one.
- Anything already published with other bytes stops the job. That needs a person, not a rerun.
- **Partial releases.** Publication across PyPI, npm and GitHub is not atomic. PyPI and npm publish independently
  after the same gate, and the GitHub release waits for both, so a failure leaves some registries published and
  others not until the rerun.
