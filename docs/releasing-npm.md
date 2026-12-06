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

On a tag push, the registries are published one after the other, each only after the one before succeeded:
`publish-npm`, then `publish` (PyPI), then `github-release`. npm goes first because its publish (the OIDC exchange,
the trusted publisher's match, provenance) is the one step no dry run rehearses. If it fails, nothing is published
anywhere, and the tag can still be deleted and pushed again (section 4).

The `publish-npm` job runs as follows.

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

   npm authenticates the command by trusted publishing (OIDC) and attaches provenance. Node is set up as npm's
   trusted-publisher guide and setup-node's OIDC example show: the registry URL named, and no package-manager cache.
   Its exact version (`PUBLISH_NODE` in `release.yml`) is the one the dry run checked.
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
`0.4.0` would block the workflow from publishing `0.4.0`. Approving it would make a local build the release,
without provenance. The bootstrap is therefore `0.0.0-bootstrap.0`, two small text files and no raso code.

**Staging a new name is a public act.** "When you stage a package that does not yet exist, npm publishes a
placeholder version of the package with the version `0.0.0-stage`. This placeholder version is publicly available,
but the staged version and its contents are not publicly available."

- From that moment, `@mmacpherson/raso` exists publicly with version `0.0.0-stage`.
- npm's pages do not say what the placeholder contains or which dist-tags it carries.
- A version identity, once used, can never be used again (unpublish policy).

**The first tag is `v0.4.0`.** Mike decided on 2026-12-06 to release 0.4.0 directly, without a release-candidate
rehearsal. So the successful npm publish of `0.4.0` is the one that validates the trusted publisher within the 2-day
window, and it is the first time the workflow's publishing jobs run at all. Later tags, prereleases included, need no
setup. Section 4 lists every point where that first run can fail.

**What you need:**

- npm CLI 11.20.0 or later (stage-only tokens) and Node 22.14.0 or later. npm's staged publishing needs at least
  11.15.0 and 22.14.0.
- 2FA enabled on the npm account.
- bash for the commands in steps 3 and 9. If your shell is fish, run `bash` first and `exit` at the end of the step.

The 2-day clock starts when the trusted publisher is created, step 6, and ends at a **successful publish**, not at the
tag push. So everything that can fail is done before step 6.

**No credential is left behind.** Step 3 uses a stage-only token for one command. These rules keep it out of every
place it could persist:

- It is pasted into `read -rs`, so it is never shown, never on a command line, and not in shell history or the
  process list.
- It is written by bash's built-in `printf`, with `umask 077`, to a config file in its own directory, **outside the
  package directory**. So npm cannot pack it, and nothing else can read it.
- The shell variable is unset on the next line.
- The package has a `files` allowlist, and the last step before staging lists exactly what would be packed, with the
  same configuration as the staging command.
- The config file is deleted straight after staging, the token is revoked at npmjs.com, and the scratch directory is
  removed in step 9.
- `--userconfig` replaces `~/.npmrc` for these commands, so nothing in `~/.npmrc` is read or written.
- Any `npm login` is followed by `npm logout`, which ends that session and removes its token from `~/.npmrc`.
- The token is still on the clipboard after you paste it. Copy something else over it.

## 3. First publish: the steps

### Before the clock

**Step 1 (fable and Mike): the release commit is ready.** These PRs have merged in order:

1. the release-workflow PR;
2. the version bump to `0.4.0`.

After the release-workflow PR merged, one dry run passed on `main`.

**Step 2 (Mike): the release dry run on the release commit.** In your raso checkout:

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

**Step 3 (Mike): stage the bootstrap.** In bash.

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

2. **Make the two scratch directories.** The package goes in `package/`, and the token's config goes in `auth/`,
   outside it:

   ```sh
   umask 077
   B=~/raso-npm-bootstrap
   mkdir -p "$B/package" "$B/auth"
   ```

3. **Write the bootstrap package.** Its `files` allowlist names the README; npm always adds `package.json`.

   ```sh
   cd "$B/package"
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
     "files": ["README.md"],
     "publishConfig": { "access": "public" }
   }
   EOF
   cat > README.md <<'EOF'
   # @mmacpherson/raso

   This version only created the package name. Install a real release: `npm install @mmacpherson/raso`.
   EOF
   ```

4. **Write the token's config**, outside the package:

   ```sh
   read -rs NPM_STAGE_TOKEN   # paste the token, press Enter; nothing is shown
   printf '//registry.npmjs.org/:_authToken=%s\n' "$NPM_STAGE_TOKEN" > "$B/auth/stage.npmrc"
   unset NPM_STAGE_TOKEN
   ```

5. **List what would be staged, with the staging command's configuration.** This is the last step before staging.

   ```sh
   cd "$B/package"
   npm pack --dry-run --json --userconfig "$B/auth/stage.npmrc" | python3 -c '
   import json, sys
   d = json.load(sys.stdin)
   d = list(d.values()) if isinstance(d, dict) else d  # npm 12 prints an object, npm 11 a list
   print(d[0]["id"]); print(*sorted(f["path"] for f in d[0]["files"]), sep="\n")'
   ```

   Compare the output with this, exactly:

   ```
   @mmacpherson/raso@0.0.0-bootstrap.0
   README.md
   package.json
   ```

   If there is any other line, stop: do not stage. Delete `"$B/auth/stage.npmrc"`, revoke the token (item 7), and
   find out why.

   This listing was checked offline with npm 12.2.3 and a fake token, on 2026-12-06. Without the `files` allowlist,
   a stray `stage.npmrc` or `notes.txt` in the package directory is packed. With it, neither is.

6. **Stage it**, with the same configuration:

   ```sh
   npm stage publish --access public --tag bootstrap --userconfig "$B/auth/stage.npmrc"
   rm "$B/auth/stage.npmrc"
   ```

   - The token does not bypass 2FA, so npm may ask for a one-time password or a browser confirmation; answer it.
   - Write down the stage ID that npm prints.
   - The `rm` runs whether or not staging succeeded. If staging failed, start again at item 4 with the same token,
     or with a new one if it has been revoked.

7. **Revoke the token** at once: npmjs.com → **Access Tokens** → `raso-bootstrap-stage` → **Delete**. Then copy
   something else to clear the token from the clipboard.

8. **Leave the scratch directory**, and leave bash if you started it:

   ```sh
   cd ~/projects/raso   # your raso checkout
   exit                 # only if you ran `bash` for this step
   ```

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

**Step 7 (Mike), immediately.** In your raso checkout, tag the SHA from step 2 and push the tag:

```sh
git tag v0.4.0 <sha from step 2>
git push origin v0.4.0
```

**Step 8 (the workflow).**

- **npm first.** The release run publishes `0.4.0` to npm with the `latest` dist-tag. Its success is the first publish
  that validates the trusted publisher. Only then does it publish to PyPI, and then it creates the GitHub release.
- **The package page** then shows the version with its README, and `0.0.0-stage` still in the version list.
- **Provenance.** npm's pages do not say how provenance is displayed. Check that the release shows it.
- **Check `latest`.** The **Versions** tab, or `npm view @mmacpherson/raso dist-tags`, shows `latest: 0.4.0`. The
  workflow's verify step has already required that.
- **If a job fails,** see "A release run fails" in section 4.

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

2. Optional: deprecate the placeholder. The website has no deprecate button, so this needs a session:

   ```sh
   npm login
   npm deprecate @mmacpherson/raso@0.0.0-stage "placeholder; install a release"
   npm logout
   ```

   Whether `0.0.0-stage` can be unpublished is not stated by npm, so leave it.

3. On the package's **Settings → Publishing access**, choose **Require two-factor authentication and disallow
   tokens**, then **Update Package Settings**. Trusted publishing is unaffected.

4. Remove the scratch directory. Its token file is already deleted:

   ```sh
   ls -A ~/raso-npm-bootstrap/auth   # prints nothing
   rm -r ~/raso-npm-bootstrap
   ```

## 4. If something goes wrong

### The trusted publisher form refuses a placeholder-only package (step 6)

npm's pages make it very likely that the placeholder counts as an existing package, but they do not state it outright.
If the form refuses, the fallback is to approve the bootstrap, so that a real version exists. That is your decision at
that point, because it makes a public artifact:

- **What approving publishes.** Approve in **Account settings → Staged Packages** (2FA). This publishes
  `0.0.0-bootstrap.0` under the `bootstrap` dist-tag, which is fixed at staging. It is not tagged `latest`. Its files
  are exactly the two that step 3's listing showed.
- **What stays public.**
  - The version identity `0.0.0-bootstrap.0` can never be reused.
  - Its two files have no provenance.
  - The bytes can be unpublished within 72 hours of publishing if nothing depends on it:
    `npm unpublish @mmacpherson/raso@0.0.0-bootstrap.0`, after `npm login`, followed by `npm logout`. That also
    removes its tag.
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

### A release run fails

The tag run's jobs go in this order. Each starts only after the jobs it needs have succeeded:

1. `check-tag`;
2. `ci` and `build-npm`, side by side, then `test-npm` after `build-npm`;
3. `gate`, after `ci` and `test-npm`;
4. `publish-npm`;
5. `publish` (PyPI);
6. `github-release`.

So what is published depends only on where the run stopped.

**First, before deleting a tag, confirm that npm does not have the version.** Check the package page's **Versions**
tab, or run `npm view @mmacpherson/raso versions` (no login needed). If `0.4.0` is listed, the version is spent on
npm: do not delete the tag. Complete the release with **Re-run failed jobs** instead.

**Two recoveries cover every case:**

- **Re-run failed jobs.** On the run's page on GitHub, choose **Re-run failed jobs**. GitHub reruns the failed job and
  the jobs after it, with the same workflow file, the same commit and the same artifacts (kept for 7 days). Jobs that
  succeeded are not rerun, so a publisher that succeeded does not publish again.
- **Fix, then tag again.** This is possible only while nothing is published anywhere. The workflow that runs for a tag
  is the one in the tagged commit, so a change to the workflow or to code needs a new commit:
  1. Delete the tag: `git push origin :refs/tags/v0.4.0`, then `git tag -d v0.4.0`.
  2. Merge the fix to `main`. The manifests still say `0.4.0`.
  3. Run the dry run on the new commit: `make release-check`. The tag run refuses a commit without one.
  4. Tag the commit it prints, and push the tag (step 7).

  **The 2-day clock keeps running** from step 6 while you fix. If it expires before a successful npm publish, delete
  and recreate the trusted publisher (above), which starts a new 2 days, then push the tag.

**Every failure point:**

| Where it fails | Published at that moment | Can the tag be deleted and pushed again? | Recovery |
|---|---|---|---|
| `check-tag`: a version mismatch, the tag not on `main`, no dry run on the commit, or a GitHub API failure | nothing | yes | A transient API failure: **Re-run failed jobs**. Otherwise: fix, then tag again. For a missing dry run, delete the tag, run `make release-check`, and tag the commit it prints: `make release-check` dispatches on a branch, so it tests that branch's current commit. |
| `ci` (the full matrix) | nothing | yes | A flaky or transient job: **Re-run failed jobs**. A real failure: fix, then tag again. |
| `build-npm`: the build, the pack, the manifest check, or the publisher toolchain check (exact Node, npm ≥ 11.5.1) | nothing | yes | Transient: **Re-run failed jobs**. Otherwise: fix, then tag again. A toolchain failure means `PUBLISH_NODE` must change in the workflow. |
| `test-npm`: the digest, the tarball test, the API suites on Node 20.6.0, 22, 24 and 26, or the demo in Chromium | nothing | yes | Transient: **Re-run failed jobs**. Otherwise: fix, then tag again. |
| `publish-npm`, before the publish command: the digest, the toolchain check, or the registry lookup (an error status, a network failure, a malformed document; or the version already there with other bytes) | nothing | yes, unless the lookup found `0.4.0` already on npm | A transient lookup failure: **Re-run failed jobs**. Other bytes already published means someone published `0.4.0` outside the workflow; stop and decide by hand, because the version is spent. |
| `publish-npm`, during `npm publish`, at the OIDC exchange or the trusted publisher's match (npm answers 401, 403 or 404, or says no publisher matches) | nothing anywhere | yes | Compare the trusted publisher's form with step 6: `mmacpherson`, `raso`, `release.yml`, `npm`, and `npm publish` ticked. **If the form was wrong,** correct it (an expired one is deleted and recreated) and **Re-run failed jobs**: the workflow is unchanged, so no new tag is needed. **If the workflow must change** (for example its environment name or its Node setup), fix, then tag again, minding the 2-day clock. |
| `publish-npm`, during `npm publish`, any other error | perhaps `0.4.0` on npm, if the registry accepted it before the error | only if npm does not list `0.4.0` | First check npm's versions. **If `0.4.0` is listed,** **Re-run failed jobs**: the lookup finds it with the same bytes and skips publishing. **If not,** as the row above. |
| `publish-npm`, after `npm publish` succeeded: the verify step does not see `0.4.0` with `latest` within 5 lookups, 30 s apart | `0.4.0` on npm | **no: the version is spent on npm.** Do not delete the tag. | **Re-run failed jobs.** The lookup then finds `0.4.0` with the same bytes and skips publishing, then PyPI and GitHub follow. If `latest` still points elsewhere, the job stops and names the command to run by hand: `npm dist-tag add @mmacpherson/raso@0.4.0 latest` (after `npm login`, then `npm logout`). Then rerun. |
| `publish` (PyPI), before or during the upload | `0.4.0` on npm; perhaps some PyPI files | **no** | **Re-run failed jobs.** `publish-npm` succeeded and is not rerun. The PyPI job compares each file with PyPI and uploads only those it lacks. A file already on PyPI with other bytes stops it, and that needs a person. |
| `github-release` | `0.4.0` on npm and on PyPI | **no** | **Re-run failed jobs.** It creates the release, or uploads only the missing assets, and never replaces one. A draft release made by hand for the tag stops it, with the commands to resolve that. |

**After 7 days** a rerun cannot download the run's artifacts, and a rebuild is not promised to give the same bytes. If
npm has `0.4.0` but PyPI or the GitHub release is incomplete by then, the remedy is a new patch version, `0.4.1`.

**What every rerun relies on:**

- Each publisher compares first and uploads only what is missing:
  - npm compares the version's integrity and dist-tag;
  - PyPI compares per file by SHA-256;
  - the GitHub release compares its assets by SHA-256 and never replaces one.
- Anything already published with other bytes stops the job. That needs a person, not a rerun.
