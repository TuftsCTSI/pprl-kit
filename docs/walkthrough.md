# Walkthrough

This walkthrough is intended for users who will set up and coordinate a project, or for developers. Most users won't need it to participate in a deployment.

pprl-kit is designed to be used by participants with minimal training, so it keeps a simple interface that limits what a user can do. On the other hand, this makes it more challenging to play around with the software and try different scenarios. The README describes how to run a demo to quickly simulate a full working project (as well as ones with issues that the software must detect), and it can optionally preserve the files so that you can investigate them.

This walkthrough demonstrates how you can manually run each step yourself, using synthetic data. This example project involves linking patients across two sites, then merging some demographic columns from each site's OMOP `person` table.

In a real project, each role would be performed by a different person, each following their own guide on their own machine. Here, you play every role yourself. pprl-kit has some safeguards to prevent users from unintentionally running all steps on a single machine, which we'll bypass in this walkthrough by setting up multiple directories, one for each role. Any `pprl` commands must be run in the correct subdirectory, and to simulate file transfers, you'll simply copy files between directories. Each set of commands says where it needs to be run, so note carefully which directory you're in before you run them.

## Before you start

1. Clone the repository, and run `uv sync` in it. This walkthrough uses developer tools that aren't included with the package on PyPI.
2. Activate the environment, so that `pprl` runs as a command: `source .venv/bin/activate` on macOS or Linux, `.venv\Scripts\Activate.ps1` in PowerShell, or `.venv\Scripts\activate.bat` in Command Prompt. Activation lasts for a single terminal session. Alternatively, you can skip activation and substitute `uv run pprl` wherever this walkthrough uses `pprl`.
3. Create the folder `build/walkthrough/` inside your clone (git ignores `build/`). Below, `walkthrough` names this folder, and every path is relative to it.

## Step 1. Coordinator: starts the project

> **Guide:** coordinator guide, step C.

The coordinator's workspace is a new folder holding the project's settings, in a file called `project.yml`.

```text
# run in walkthrough
mkdir coordinator
```

Create `coordinator/project.yml`:

```yaml
name: Walkthrough project
output: merged_dataset
sites: [site_a, site_b]
people:
  - {name: Jo Example, email: jo@example.org, role: coordinator}
  - {name: Ana Example, email: ana@example.org, site: site_a}
  - {name: Ben Example, email: ben@example.org, site: site_b}
  - {name: Lee Example, email: lee@example.org, role: link}
  - {name: Max Example, email: max@example.org, role: merge}
  - {name: Rae Example, email: rae@example.org, role: recipient}
waive_role_separation: false
patient_id: person_id
fields:
  name: {type: text, share: 0.45, required_for_hashing: false}
  city: {type: text, share: 0.10, required_for_hashing: false}
  state: {type: state, share: 0.05, required_for_hashing: false}
  zip: {type: zip, share: 0.15, required_for_hashing: false}
  dob: {type: date, share: 0.25, required_for_hashing: false}
hashing:
  bits: 1024
  fill: 0.5
  xor_folds: 0
  record_salt: null
linkage:
  threshold: 0.90
tables:
  person:
    primary_key: [person_id]
    keep:
      - not_empty: year_of_birth
    columns:
      year_of_birth: {prefer: []}
      gender_concept_id: {same_row_as: year_of_birth}
      race_concept_id: {same_row_as: year_of_birth}
      ethnicity_concept_id: {same_row_as: year_of_birth}
```

`pprl` has no defaults for these settings: it refuses a file that leaves one out.

What these settings mean:

- **`output`** is what the project produces: here, a merged dataset.
- **`sites`** lists every site once. A project has from 2 to 50 sites. Their order is used throughout: in the guides, the bundles and the report, and when the merge agent breaks ties between a person's rows, the first site first.
- **`people`** lists each participant, with their name, their email address, and the role or site they hold. Each site has exactly one participant. Only the guides show the names and addresses.
- **`waive_role_separation`** is `false`, since each role is held by a different person.
- **`patient_id`** names the column in each site's exports that holds the site's own patient id.
- **`fields`** are the identifying details to hash, each with its type, its share, and whether a patient must have a value in it to be linked. A project has at most 50 fields. A field's share is the part of a record's bit positions that it writes, and the shares add up to 1.
- **`hashing`** says how records are hashed. Each setting is an input to hashing: a record is hashed into `bits` bits, of which a patient with every field sets about `fill`. The hash is then folded in half `xor_folds` times, and `record_salt` salts it by a field's value, so that only records with the same value can match: a patient whose value differs between sites is not linked. Those two are not used here, so they are `0` and `null`. `pprl invite` notes how long the hashes the link agent compares will be, and how many of their bits a full record sets.
- **`linkage`** says how hashes are compared.
- The shares, **`bits`**, **`fill`** and **`threshold`** are just example values here.
- **`tables`** describes each clinical table the sites send. Each site's table must have the columns listed under `columns`, plus the primary key. Any other column is ignored. A project has at most 50 tables, each with at most 1,000 columns, 50 rules under `keep` and 100 partitions. A column's `prefer` has at most 20 strategies. A `one_of` rule lists at most 10,000 values, and a strategy's list at most 100, each of at most 200 characters.
  - **`keep`** says which rows belong in the study: here, people with a year of birth.
  - **`columns`** tells the merge agent how to combine a person's rows from different sites. A column's `prefer` lists strategies, such as `highest: score`, each of which ranks the rows by a column. A row with a value comes first, a tie under one strategy goes to the next, and a tie under every one goes to the first site in `sites`. Here, `prefer` is empty, so a linked person's year of birth comes from the first site in `sites` that has one, and their gender, race and ethnicity come from the same row, so a person's details are never mixed from different sites. The order of the rules sets the order of the merged table's columns.
  - `prefer` has these strategies, which are not used here:
    - `highest: <column>` and `lowest: <column>` keep the largest or smallest number.
    - `latest: <column>` and `earliest: <column>` keep the latest or earliest date.
    - `first_of: {<column>: [high, medium, low]}` keeps the value that is listed first, so list the best value first. Every value in the data must be listed, here or in an earlier `not_one_of`.
    - `one_of: {<column>: [clinician, registry]}` prefers the listed values to any other, and ranks them equally. Another value is kept only if no site has a listed one. (Under `keep`, `one_of` instead leaves out every row with another value.)
    - `not_one_of: {<column>: [Unknown, 999]}` prefers any other value to those listed, which must be written exactly as in the data. A listed value is kept only if no site has another. The strategies after it skip the listed values of that column, so `highest` does not refuse "Unknown".
  - pprl does not check whether a combination of strategies makes sense for the data. Put `not_one_of` first, since a placeholder such as 999 can win the strategies before it. After a strategy that ranks a column's values, only rows with equal values in that column are left for the next one.
  - A column with no rule never leaves the site. Here, those are the site's internal ids, `location_id`, `provider_id` and `care_site_id`, every `*_source_value` and `*_source_concept_id` column, and the month, day and time of birth. Leave such a column out of `columns`, rather than writing `drop_after_merge: true`: such a column is still sent to the merge agent, takes part in merging, and can decide which row the other columns take their values from. Only then is it left out of the merged table.
  - So the merged dataset holds no exact dates and no internal ids. To meet HIPAA's Safe Harbor method, a real project would also group the years of birth of people over 89 into one category.

Every participant installs the release of pprl-kit that the coordinator runs, which their guide names. pprl refuses files from any other release.

Each role follows a guide written for this project, covering what to install, which files to export or expect, which commands to run, and what to send to whom. The guides are generated from `project.yml`.

```text
# run in walkthrough/coordinator
pprl invite
```

`invite` checks every setting, then makes the folder the coordinator's workspace for a new project. It writes each role's invitation and guide, such as `coordinator/outbox/site_a/site_a.invitation.pprl` and `coordinator/outbox/site_a/site_a.guide.pdf`, and the coordinator's own guide, `coordinator/coordinator.guide.pdf`. An invitation holds the project, the role it is for, and the coordinator's public signing key, which is all a role needs to make its workspace and its key pair, and to check its bundle's signature. A site's also holds the settings that check its exports, but no field's share, no hashing setting and no key. The settings are fixed from now on: `pprl bundles` and `pprl report` refuse `project.yml` if it changes.

Files that should be transferred are written to a workspace's `outbox/`.

## Step 2. Transfer: coordinator → every role

> **Guide:** coordinator guide, step D; site guide, step C; link guide, step C; merge guide, step C; recipient guide, step C.

The coordinator sends each role the invitation and the guide in their corresponding outbox subfolder. Each role saves them in a new, empty folder.

```text
# run in walkthrough
mkdir site_a
mkdir site_b
mkdir link
mkdir merge
mkdir recipient
cp coordinator/outbox/site_a/* site_a/
cp coordinator/outbox/site_b/* site_b/
cp coordinator/outbox/link/* link/
cp coordinator/outbox/merge/* merge/
cp coordinator/outbox/recipient/* recipient/
```

## Step 3. Site participants, link agent, merge agent and recipient: create the workspaces

> **Guide:** site guide, step C; link guide, step C; merge guide, step C; recipient guide, step C.

```text
# run in walkthrough/site_a
pprl init
```

```text
# run in walkthrough/site_b
pprl init
```

```text
# run in walkthrough/link
pprl init
```

```text
# run in walkthrough/merge
pprl init
```

```text
# run in walkthrough/recipient
pprl init
```

`init` reads the role from the invitation and makes the folder a workspace. It lists each file it creates, including the key pair:

- `site_a/site_a.private_key.pprl`: the private key
- `site_a/outbox/coordinator/site_a.public_key.pprl`: the public key, to send to the coordinator

Each role uses their own workspace throughout the whole project.

## Step 4. Transfer: every role → coordinator

> **Guide:** site guide, step D; link guide, step D; merge guide, step D; recipient guide, step D; coordinator guide, step E.

Each role sends their public key to the coordinator by encrypted email.

```text
# run in walkthrough
cp site_a/outbox/coordinator/site_a.public_key.pprl coordinator/
cp site_b/outbox/coordinator/site_b.public_key.pprl coordinator/
cp link/outbox/coordinator/link.public_key.pprl coordinator/
cp merge/outbox/coordinator/merge.public_key.pprl coordinator/
cp recipient/outbox/coordinator/recipient.public_key.pprl coordinator/
```

## Step 5. Coordinator: writes the bundles

> **Guide:** coordinator guide, step E.

At this point, we'll generate synthetic data for the walkthrough.

Create `coordinator/synth.yml`:

```yaml
seed: 2026
sites: [site_a, site_b]
outputs: [omop, patients]
concept:
  - {id: 0, name: No matching concept}
  - {id: 8507, name: MALE}
  - {id: 8532, name: FEMALE}
  - {id: 8551, name: UNKNOWN}
  - {id: 8521, name: OTHER}
  - {id: 8527, name: White}
  - {id: 8516, name: Black or African American}
  - {id: 8515, name: Asian}
  - {id: 8657, name: American Indian or Alaska Native}
  - {id: 8557, name: Native Hawaiian or Other Pacific Islander}
  - {id: 8552, name: Unknown race}
  - {id: 38003563, name: Hispanic or Latino}
  - {id: 38003564, name: Not Hispanic or Latino}
generated_individuals:
  - sites: [site_a, site_b]
    count: 100
  - sites: [site_a]
    count: 900
  - sites: [site_b]
    count: 900
person_locations: true
person_attributes:
  gender_concept_id:
    change_rate: 0.0
    pool:
      - {value: MALE, weight: 10}
      - {value: FEMALE, weight: 10}
      - {value: UNKNOWN, weight: 1}
      - {value: OTHER, weight: 1}
      - {value: No matching concept, weight: 1}
  race_concept_id:
    change_rate: 0.05
    pool:
      - {value: White, weight: 12}
      - {value: Black or African American, weight: 4}
      - {value: Asian, weight: 2}
      - {value: American Indian or Alaska Native, weight: 1}
      - {value: Native Hawaiian or Other Pacific Islander, weight: 1}
      - {value: Unknown race, weight: 1}
      - {value: No matching concept, weight: 1}
  ethnicity_concept_id:
    change_rate: 0.05
    pool:
      - {value: Not Hispanic or Latino, weight: 16}
      - {value: Hispanic or Latino, weight: 4}
      - {value: No matching concept, weight: 1}
  care_site_id:
    change_rate: 0.0
    pool:
      - {value: 1, weight: 1}
      - {value: 2, weight: 1}
  provider_id:
    change_rate: 0.0
    pool:
      - {value: 1, weight: 1}
      - {value: 2, weight: 1}
pii:
  name:
    typos: {rate: 0.05, max_edits: 1}
```

This scenario creates 1,900 people:

- 100 with records at both sites
- 900 more at site_a only
- 900 more at site_b only

So each site has 1,000 patients, of whom only 100 are at the other site too. Some names get a simulated typo. The fixed `seed` means you get the same dataset every time.

The rest of the file fills each site's `person` table:

- **`concept`** names the concepts, so each person's row holds both the concept id and its name, in the `*_source_value` column. It includes some OMOP gender, race and ethnicity concepts, and concept 0, which OMOP uses for a value that maps to no concept. Each pool can draw 0.
- **`person_attributes`** draws each person's gender, race, ethnicity, care site and provider from a pool. A `change_rate` is the chance that a site records a person's value differently: here, a few people shared by both sites have a different race or ethnicity at each.
- **`person_locations`** gives each person a row in the site's `location` table, and its `location_id` in `person`.

```text
# run in walkthrough
uv run --directory ../.. python -m tools.synth build/walkthrough/coordinator/synth.yml
```

```text
# run in walkthrough/coordinator
pprl bundles
```

- `synth` is a developer tool, not part of pprl. `--directory ../..` runs it in your clone, where the tool is, so the file's path starts from there. It reads `synth.yml` and, beside it, writes a folder for each site: `coordinator/synth/site_a/` and `coordinator/synth/site_b/`. Each holds the site's patient file, `patients.csv`, and the site's OMOP tables, in `OMOP/`. They stand in for each site's exports. This project uses only `OMOP/person.csv`; leave the other tables where they are. A person shared by both sites has the same `person_id` at both, which would not apply to a real project. Here, it lets you check the linkage against the truth.
- `bundles` needs the public key of every site, both agents and the recipient. It writes each role's bundle: `coordinator/outbox/site_a/site_a.bundle.pprl`, `coordinator/outbox/site_b/site_b.bundle.pprl`, `coordinator/outbox/link/link.bundle.pprl`, `coordinator/outbox/merge/merge.bundle.pprl` and `coordinator/outbox/recipient/recipient.bundle.pprl`. Each holds only the settings its role needs, and the keys it needs:
  - Each site's bundle holds the project's single secret, locked to that site's public key, with the link agent's and the merge agent's public keys beside it. The sites lock their hashes and tables to those keys.
  - The merge agent's bundle holds the recipient's public key, to lock the merged dataset to.
  - The recipient's bundle holds the merge agent's public signing key, to check the merged dataset's signature with.

`bundles` keeps no copy of the secret, so only each site can unlock it from that site's bundle.

## Step 6. Transfer: coordinator → every role

> **Guide:** coordinator guide, step E; site guide, step D; link guide, step D; merge guide, step D; recipient guide, step D.

The coordinator sends each participant their bundle by encrypted email. They each save it in their workspace.

```text
# run in walkthrough
cp coordinator/outbox/site_a/site_a.bundle.pprl site_a/
cp coordinator/outbox/site_b/site_b.bundle.pprl site_b/
cp coordinator/outbox/link/link.bundle.pprl link/
cp coordinator/outbox/merge/merge.bundle.pprl merge/
cp coordinator/outbox/recipient/recipient.bundle.pprl recipient/
```

## Step 7. Site participants: export the tables

> **Guide:** site guide, step E.

Each site participant prepares their clinical tables according to the guide. The site participant saves each table in the workspace's `tables` folder. Here, the synthetic files from step 5 stand in for the exports.

```text
# run in walkthrough
mkdir site_a/tables
cp coordinator/synth/site_a/OMOP/person.csv site_a/tables/
mkdir site_b/tables
cp coordinator/synth/site_b/OMOP/person.csv site_b/tables/
```

## Step 8. Site participants: export the patient files

> **Guide:** site guide, step F.

Each site participant exports the patient file, with the identifying details the guide asks for, to the workspace as `patients.csv`.

```text
# run in walkthrough
cp coordinator/synth/site_a/patients.csv site_a/
cp coordinator/synth/site_b/patients.csv site_b/
```

## Step 9. Site participants: hash

> **Guide:** site guide, step G.

```text
# run in walkthrough/site_a
pprl hash
```

```text
# run in walkthrough/site_b
pprl hash
```

`hash` checks the tables, then the patient file, and reports every issue it detects in both before it writes anything.

- It checks that each table has the columns the bundle names, and that no two rows share a primary key. It names the columns it ignores: here, the internal ids, the `*_source_value` and `*_source_concept_id` columns, and the rest of the date of birth. They never leave the site.
- It checks that `merge` will be able to compare the values it needs to. Here, there is nothing to check: `prefer` is empty, so it compares no values.
- It keeps only the rows the project's `keep` rules allow, and reports how many rows each rule left out. Here, it keeps every row: every synthetic person has a year of birth. The patients with a kept row are the study's patients.
- It checks the patient file (invalid encoding, repeated id, or misformatted column), and leaves out patients who aren't included in the study.
- It warns of each patient in the study who can't be linked: one with no row in the file, no identifying values, or no value in a field that `project.yml` marks `required_for_hashing: true` (here, none). Their rows in the tables are still kept. Where the records hold what's missing, the site corrects its export, deletes `site_a.prepared.pprl` and `outbox/link/site_a.hashes.pprl` before sending it, and runs `pprl hash` again.
- It gives each patient a `study_id`, and unlocks the secret with the site's private key.
- It writes `site_a.prepared.pprl` (or site_b's), holding the kept rows, the table pairing each `person_id` with its `study_id`, and the patients who can't be linked, but no identifying details.
- It writes `outbox/link/site_a.hashes.pprl` (or site_b's): each record's `study_id` and its hash, and nothing else. The file is locked to the link agent's public key, from the site's secret file, so only the link agent can open it.

## Step 10. Transfer: site participants → link agent

> **Guide:** site guide, step H; link guide, step E.

Each site participant sends the hashes to the link agent through their secure channel. The site's tables will not be used until step 13.

```text
# run in walkthrough
cp site_a/outbox/link/site_a.hashes.pprl link/
cp site_b/outbox/link/site_b.hashes.pprl link/
```

## Step 11. Link agent: links

> **Guide:** link guide, step E.

```text
# run in walkthrough/link
pprl link
```

`link` unlocks each site's hashes with the link agent's private key, compares them, and writes a linkage file for each site, `outbox/site_a/site_a.linkage.pprl` and `outbox/site_b/site_b.linkage.pprl`. Each gives every one of its site's `study_id`s a random group id. It links pairs, one record from each site: the two records of a pair share a group id, and every other record has one of its own. Expect close to 100 pairs, one for each person at both sites. A shared person whose two records score below the threshold, for example because of a typo in the name, stays as two records, as some true matches do in a real project. Then it deletes the hash files.

`link` also writes the linkage summary to the link agent's log, and only there: the same-secret check, the count of linked records for each pair of sites, the best scores, the estimate of false pairs, any findings, such as a pair of sites that linked no records, and a histogram of best scores. It holds counts only. The link agent can act on none of it, so `link` doesn't show it: the coordinator reads it in the link agent's receipt (step 23).

Now open `link/link.log`. It holds every run in this workspace since `init`, line for line as the terminal showed it, with two differences:

- the folder's name, and anything else you typed, are written as `<withheld>`
- technical details, marked `[INFO]`, help the coordinator find what went wrong if there's a problem

## Step 12. Transfer: link agent → site participants

> **Guide:** link guide, step F; site guide, step I.

The link agent sends each site participant the site's linkage file through their secure channel, and nothing else.

```text
# run in walkthrough
cp link/outbox/site_a/site_a.linkage.pprl site_a/
cp link/outbox/site_b/site_b.linkage.pprl site_b/
```

## Step 13. Site participants: pack

> **Guide:** site guide, step J.

Each site participant packs the site's tables once its linkage file is in.

```text
# run in walkthrough/site_a
pprl pack
```

```text
# run in walkthrough/site_b
pprl pack
```

`pack` checks that the linkage file was linked from the hashes the site sent, still in `outbox/link/`. It re-checks the rows `hash` kept against the project's rules, and writes them to `outbox/merge/site_a.tables.pprl` (or site_b's), with each `person_id` replaced by a person key. The person key is made with the project's secret from the group id that the linkage file gives the patient's `study_id`, so a linked person's rows have the same person key at both sites. Neither the site's own ids, nor its `study_id`s, nor the group ids leave the site, so the merge agent can't join its rows to the link agent's results. The file is locked to the merge agent's public key, from the site's secret file, so only the merge agent can open it.

## Step 14. Transfer: site participants → merge agent

> **Guide:** site guide, step K; merge guide, step E.

Each site participant sends the tables to the merge agent through their secure channel.

```text
# run in walkthrough
cp site_a/outbox/merge/site_a.tables.pprl merge/
cp site_b/outbox/merge/site_b.tables.pprl merge/
```

## Step 15. Merge agent: merges

> **Guide:** merge guide, step E.

Once every site's tables are in, the merge agent merges them.

```text
# run in walkthrough/merge
pprl merge
```

First, `merge` checks that every site's tables were packed with linkage files from the same run of `link`, and unlocks them with the merge agent's private key. Then it writes `outbox/recipient/merged.pprl`, the merged dataset, locked to the recipient's public key, from its bundle, and signed with the merge agent's signing key. Its table, `person`, has one row per person:

- Each person gets a new `person_id`, a random shuffle of 1 to the number of people, so neither the sites' ids nor the person keys remain.
- Each linked person gets a single row, with site_a's values, since site_a is first in `sites`.
- Each record that linked to no other (each site's unshared people, and any shared person whose records didn't link) has a person key of its own, and becomes a person of its own.
- So the merged table has one row fewer than the sites sent for each linked pair.

`merge` also writes to the merge agent's log, for each column, how many merged rows had different values at the two sites. Here, the sites agree on every linked person's year of birth and gender, which `synth.yml` never changes between sites, so the agreement is more evidence that the links are true matches. They differ on race and ethnicity for a few people, from the `change_rate` in `synth.yml`; the merged rows take site_a's values. The coordinator reads these counts in the merge agent's receipt (step 23).

## Step 16. Transfer: merge agent → recipient

> **Guide:** merge guide, step F; recipient guide, step E.

The merge agent sends the recipient the merged dataset through their secure channel.

```text
# run in walkthrough
cp merge/outbox/recipient/merged.pprl recipient/
```

## Step 17. Recipient: unpacks the merged dataset

> **Guide:** recipient guide, step E.

```text
# run in walkthrough/recipient
pprl unpack
```

`unpack` first checks the merged file's signature with the merge agent's public signing key, from its bundle. A file that the merge agent didn't sign, or that has changed since, is refused before anything is unlocked. Then it unlocks the file with the recipient's private key, and writes the folder `recipient/merged/`, with one CSV file for each table: here, `merged/person.csv`, with one row per person.

## Step 18. Recipient: stores the merged dataset

> **Guide:** recipient guide, step F.

In a real project, the recipient now moves `merged/` to the storage the organization has approved for the merged dataset, before opening any file in it. Here, the data is made up, so open `merged/person.csv` where it is. The recipient's `pprl destroy`, in step 21, deletes it.

## Step 19. Transfer: recipient → coordinator

> **Guide:** recipient guide, step F; coordinator guide, step F.

The recipient tells the coordinator, by encrypted email, that the merged dataset is stored. There is no file to copy; in a real project, it's a message.

## Step 20. Transfer: coordinator → every role

> **Guide:** coordinator guide, step F; site guide, step L; link guide, step G; merge guide, step G; recipient guide, step G.

Once the recipient says that the merged dataset is stored, the coordinator signals everyone to wrap up: the project's transfers are complete, and the workspaces may be destroyed.

## Step 21. Site participants, link agent, merge agent and recipient: destroy the workspaces

> **Guide:** site guide, step L; link guide, step G; merge guide, step G; recipient guide, step G.

```text
# run in walkthrough/site_a
pprl destroy
```

```text
# run in walkthrough/site_b
pprl destroy
```

```text
# run in walkthrough/link
pprl destroy
```

```text
# run in walkthrough/merge
pprl destroy
```

```text
# run in walkthrough/recipient
pprl destroy
```

This deletes every file in each workspace. Each workspace keeps only its receipt, in `outbox/coordinator/`.

## Step 22. Transfer: every role → coordinator

> **Guide:** site guide, step L; link guide, step G; merge guide, step G; recipient guide, step G; coordinator guide, step F.

Each site participant, the link agent, the merge agent and the recipient send their receipts to the coordinator by encrypted email.

```text
# run in walkthrough
cp site_a/outbox/coordinator/site_a.receipt.txt coordinator/
cp site_b/outbox/coordinator/site_b.receipt.txt coordinator/
cp link/outbox/coordinator/link.receipt.txt coordinator/
cp merge/outbox/coordinator/merge.receipt.txt coordinator/
cp recipient/outbox/coordinator/recipient.receipt.txt coordinator/
```

## Step 23. Coordinator: reads the linkage summary

> **Guide:** coordinator guide, step F.

The coordinator reviews the receipts for any issues. The link agent's receipt includes a summary of the linkage quality, and the merge agent's the counts of values that differed between the sites.

## Step 24. Coordinator: destroys the workspace

> **Guide:** coordinator guide, step F.

With every receipt read, the coordinator destroys the coordinator workspace.

```text
# run in walkthrough/coordinator
pprl destroy
```

This deletes the receipts the coordinator received, along with everything else, and leaves only the coordinator's receipt, `coordinator/outbox/coordinator/coordinator.receipt.txt`.

Every workspace now holds only its receipt. In a real project, the only copy of the data left is the recipient's merged dataset. Here, you can delete `build/walkthrough/` when you're done.
