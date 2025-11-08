#!/bin/bash
# Quick commit script

if [ -z "$1" ]; then
    echo "Usage: ./git_commit.sh 'commit message'"
    exit 1
fi

git add .
git commit -m "$1"
git push origin main

echo "✅ Pushed to GitHub!"
